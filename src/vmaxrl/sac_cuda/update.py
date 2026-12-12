"""vmaxrl.sac_cuda.update -- the SAC update of vmaxrl.algos_sac with its matrix products, optimizer steps,
replay sampling and critic-loss reductions done by the CUDA kernels of this package.

make_update(obs_dim, act_dim, compute_dtype=, target_entropy=, log_std_max=, freeze_alpha=) returns
update(state) -> (state, info), a drop-in for algos_sac.make_algo(...)["update"]: the same TrainState in and
out, the same info keys (c_loss, alpha, entropy), the same statements in the same order (algos_sac's
_update_with_draws), with these launches per update (each covers every lane):
  sampling (sac_samp: key split, randint, the five row gathers, the normal draws' uniforms, grad_step + 1);
  actor forward over [next_obs; obs]: L0, L1, head (3 GEMMs);
  target and online critics on [next_obs, a_next] and [obs, act]: L0, L1 + q partial dots (2 GEMMs, 4 groups);
  critic loss backward reductions (sac_lsr), dz0 (1 GEMM), the critic weight and bias gradients (1 GEMM);
  critic clip + Adam + Polyak target update (+ the temperature step) (sac_opt);
  the new critic on [obs, a_pi]: L0, L1 + q partials (2 GEMMs), its backward to the action fused with the
  actor head backward (2 GEMMs), the actor body backward (2 GEMMs), the actor weight gradients (1 GEMM);
  actor clip + Adam (sac_opt).
compute_dtype "bfloat16" runs every GEMM on bfloat16 tensor cores (gg precision 2) with the bfloat16 mode's
rounding points (gg_ops, sac_gg.cu, sac_lsr.cu); "float32" (or None) runs TF32, or 3xTF32 when
jax_default_matmul_precision is "highest" / "float32" at trace time.

Requirements (sac_cuda.can_accelerate checks them before this is built): hidden width 256, batch 256, a CUDA
card of compute capability 8.0 or newer, float32 parameters and buffers.  The sampling kernel reproduces
jax.random for raw threefry keys with jax_threefry_partitionable off (the engine's setting); otherwise the
draws are made by jax and the rest of the update still runs on the kernels.
"""
import jax
import jax.numpy as jnp
import optax

from . import gg_ops as K
from . import lsr_ops as LS
from . import opt_ops as OP
from . import samp_ops as SM

H = 256
QN = (("Dense_0", "Dense_1", "Dense_2"), ("Dense_3", "Dense_4", "Dense_5"))


def _balanced(x, other, ans):
    """d ans / d x for ans = min(x, other) or max(x, other), lax's balanced tie rule."""
    return jnp.where(x == ans, jnp.where(other == ans, 0.5, 1.0), 0.0).astype(x.dtype)


def setup(compute_dtype, arch=None):
    """Build (or load) and register every library the update needs; returns {"sampling": (ok, reason)}."""
    K.setup(None, K.precs_for(compute_dtype), arch=arch)
    OP.setup(arch=arch)
    LS.setup(arch=arch)
    samp = SM.supported()
    if samp[0]:
        SM.setup(arch=arch)
    return {"sampling": samp}


def make_update(obs_dim, act_dim, compute_dtype="bfloat16", target_entropy=None, log_std_max=2.0,
                freeze_alpha=False, actor_obs_dim=None, do_setup=True):
    from .. import algos_sac as M
    if compute_dtype not in (None, "float32", "bfloat16"):
        raise ValueError("compute_dtype must be 'float32' or 'bfloat16', got %r" % (compute_dtype,))
    lowp = compute_dtype == "bfloat16"
    if do_setup:
        setup(compute_dtype)
    use_samp = SM.supported()[0]
    B, GAMMA, TAU, LR = M.BATCH_SIZE, M.GAMMA, M.TAU, M.LR
    if B != 256:
        raise ValueError("the SAC CUDA update needs batch size 256, got %d" % B)
    O, A = int(obs_dim), int(act_dim)
    O_a = O if actor_obs_dim is None else int(actor_obs_dim)
    if not (1 <= O_a <= O):
        raise ValueError("actor_obs_dim must be in [1, %d], got %r" % (O, actor_obs_dim))
    OA = O + A
    te = -float(A) if target_entropy is None else float(target_entropy)
    lsmax = float(log_std_max)
    freeze = bool(freeze_alpha)
    # The temperature's Adam step and exp(log_alpha) inside the kernels (needs the sampling kernel's key
    # launch; no temperature step at all with freeze_alpha).
    alf = use_samp and not freeze
    aux_opt = optax.adam(LR)

    def sample(mu, ls, eps):
        std = jnp.exp(ls)
        u = mu + std * eps
        a = jnp.tanh(u)
        lp = -0.5 * jnp.sum(eps**2 + 2*ls + jnp.log(2*jnp.pi), axis=-1)
        lp -= jnp.sum(jnp.log(1 - a**2 + 1e-6), axis=-1)
        return std, a, lp

    def qn(P, h, i):
        return P[QN[h][i]]

    def critic_forward(Ps, Xs, store, site, prec, epi="qpart", b2=None):
        """Ps: [(params, head)], Xs: per group a pair ([B, O], [B, A]) read as their concatenation; store: per
        group bool (keep h1); site: launch label prefix ("c" / "n": sites <site>L0, <site>L1q).
        -> h0 [G, B, H], h1 [n stored, B, H] (or None), q [G, B]."""
        G = len(Ps)
        (h0,) = K.gg("nn", "relu", [
            dict(a=(Xs[g][0], 0, O), a2=(Xs[g][1], 0, A, O), b=(qn(P, h, 0)["kernel"], 0, H), M=B, N=H, K=OA,
                 bias=(qn(P, h, 0)["bias"], 0), c=(0, g * B * H, H))
            for g, (P, h) in enumerate(Ps)], [(G, B, H)], site=site + "L0", prec=prec)
        ns = sum(store)
        NT = K.ntiles(H, K.site_cfg(site + "L1q", K.mask_of(prec)))
        groups, j = [], 0
        for g, (P, h) in enumerate(Ps):
            d = dict(a=(h0, g * B * H, H), b=(qn(P, h, 1)["kernel"], 0, H), M=B, N=H, K=H,
                     bias=(qn(P, h, 1)["bias"], 0), aux=(qn(P, h, 2)["kernel"], 0),
                     cs=(1 if ns else 0, g * NT * B))
            if store[g]:
                d["c"] = (0, j * B * H, H)
                j += 1
            groups.append(d)
        outs = ([(ns, B, H)] if ns else []) + [(G, NT, B)]
        res = K.gg("nn", epi, groups, outs, site=site + "L1q", prec=prec)
        h1, parts = (res[0], res[1]) if ns else (None, res[0])
        s = parts[:, 0]
        for t in range(1, NT):
            s = s + parts[:, t]
        if b2 is None:
            b2 = jnp.stack([qn(P, h, 2)["bias"][0] for P, h in Ps])
        return h0, h1, s + b2[:, None]

    def back_mask(dz1, W1s, mask, moff, site, prec, scale=None):
        """dz0[j] = where(mask[moff + j] > 0, dz1[j] @ W1s[j]^T, 0), 2 groups; scale [2, B]: rows times
        scale[j] (a power of two or 0)."""
        (dz0,) = K.gg("nt", "mask", [
            dict(a=(dz1, j * B * H, H), b=(W1s[j], 0, H), M=B, N=H, K=H,
                 mask=(mask, (moff + j) * B * H, H), c=(0, j * B * H, H),
                 aux=None if scale is None else (scale, j * B))
            for j in range(len(W1s))], [(len(W1s), B, H)], site=site, prec=prec)
        return dz0

    def update(state):
        prec = K.PREC_BF16 if lowp else K.current_prec()
        cP = state.critic_params["params"]
        tP = state.target_critic_params["params"]
        if use_samp:
            # the first critic forward's q-head biases (target 0, 1, online 0, 1), stacked by the key launch
            sb2 = tuple(qn(P, h, 2)["bias"] for P, h in ((tP, 0), (tP, 1), (cP, 0), (cP, 1)))
            so = SM.sample(state.rng, state.buffer, B, A, state.grad_step,
                           la=state.aux_param if alf else None, copies=sb2)
            rng, obs_b, act_b, rew_b, nobs_b, done_b, u1, u2, gs1 = so[:9]
            alpha = so[9] if alf else jnp.exp(state.aux_param)
            b2c = so[-1]
            noise, noise2 = SM.normal(u1), SM.normal(u2)
        else:
            rng, key_sample, key_target, key_actor = jax.random.split(state.rng, 4)
            alpha = jnp.exp(state.aux_param)
            idx = jax.random.randint(key_sample, (B,), 0, state.buffer.size)
            obs_b = state.buffer.obs[idx]
            act_b = state.buffer.action[idx]
            rew_b = state.buffer.reward[idx]
            nobs_b = state.buffer.next_obs[idx]
            done_b = state.buffer.done[idx]
            noise = jax.random.normal(key_target, (B, A))
            noise2 = jax.random.normal(key_actor, (B, A))
            gs1, b2c = state.grad_step + 1, None

        # actor forward over [next_obs[:, :O_a]; obs[:, :O_a]] (2 groups writing the stacked rows), head
        # Leading dimension stays O so asymmetric actor-critic reads the actor prefix in place (zero copy).
        aP = state.actor_params["params"]
        (ah0,) = K.gg("nn", "relu", [
            dict(a=(x, 0, O), b=(aP["Dense_0"]["kernel"], 0, H), M=B, N=H, K=O_a,
                 bias=(aP["Dense_0"]["bias"], 0), c=(0, r * B * H, H))
            for r, x in enumerate((nobs_b, obs_b))], [(2 * B, H)], site="aL0", prec=prec)
        (ah1,) = K.gg("nn", "relu", [
            dict(a=(ah0, 0, H), b=(aP["Dense_1"]["kernel"], 0, H), M=2 * B, N=H, K=H,
                 bias=(aP["Dense_1"]["bias"], 0), c=(0, 0, H))], [(2 * B, H)], site="aL1", prec=prec)
        amu, als_raw = K.gg("nn", "store", [
            dict(a=(ah1, 0, H), b=(aP[n]["kernel"], 0, A), M=2 * B, N=A, K=H,
                 bias=(aP[n]["bias"], 0), c=(i, 0, A))
            for i, n in enumerate(("Dense_2", "Dense_3"))], [(2 * B, A), (2 * B, A)], site="head", prec=prec)
        als = jnp.clip(als_raw, -20.0, lsmax)
        _, a_next, lp_next = sample(amu[:B], als[:B], noise)
        std, a_pi, lp = sample(amu[B:], als[B:], noise2)

        # target critic on [next_obs, a_next], online critic on [obs, act], 4 groups
        xt, xc = (nobs_b, a_next), (obs_b, act_b)
        h0, h1c, q = critic_forward([(tP, 0), (tP, 1), (cP, 0), (cP, 1)], [xt, xt, xc, xc],
                                    [False, False, True, True], "c", prec, b2=b2c)

        # TD target, critic loss residuals (c_loss itself is formed by the optimizer call)
        td_target = rew_b + GAMMA * (1.0 - done_b) * (jnp.minimum(q[0], q[1]) - alpha * lp_next)
        d = q[2:] - td_target[None]

        # critic backward (online groups)
        dz1, gw0, gw1, gb0, gb1, ss0, ss1 = LS.loss_back(h1c, d, qn(cP, 0, 2)["kernel"], qn(cP, 1, 2)["kernel"],
                                                        lowp=lowp)
        dz0 = back_mask(dz1, [qn(cP, h, 1)["kernel"] for h in range(2)], h0, 2, "dz0", prec)
        r = K.gg("tn", "store", [
            dict(a=(h0, (2 + j) * B * H, H), b=(dz1, j * B * H, H), M=H, N=H, K=B, c=(j, 0, H), cs=(2 + j, 0))
            for j in range(2)] + [
            dict(a=(obs_b, 0, O), a2=(act_b, 0, A, O), b=(dz0, j * B * H, H), M=OA, N=H, K=B,
                 c=(4 + j, 0, H), cs=(6 + j, 0)) for j in range(2)],
            [(H, H)] * 2 + [(H,)] * 2 + [(OA, H)] * 2 + [(H,)] * 2, site="cwg", prec=prec)
        dW1, db1, dW0, db0 = r[0:2], r[2:4], r[4:6], r[6:8]
        dW2, db2 = (gw0, gw1), (gb0, gb1)
        out = {}
        for h in range(2):
            out[QN[h][0]] = {"bias": db0[h], "kernel": dW0[h]}
            out[QN[h][1]] = {"bias": db1[h], "kernel": dW1[h]}
            out[QN[h][2]] = {"bias": db2[h][None], "kernel": dW2[h][:, None]}
        c_grads = {"params": out}

        # critic clip + Adam + Polyak target update (+ the temperature step); entropy and c_loss from their sums
        info_sums = (jnp.sum(lp), ss0, ss1, B)
        al_in = None
        if alf:   # d(alpha loss)/d(alpha), the sum XLA's gradient forms before its product with exp(log_alpha)
            lp_sg0 = jax.lax.stop_gradient(lp)
            gsum = jax.grad(lambda e: -jnp.mean(e * (lp_sg0 + te)))(alpha)
            al_in = (gsum, state.aux_param, state.aux_opt_state)
        # the new q-head layer-2 biases also come back stacked, for the second critic forward
        cpi = OP.leaf_indices(state.critic_params, lambda pa: pa[-1] == "bias" and pa[-2] in (QN[0][2], QN[1][2]))
        assert len(cpi) == 2, cpi
        r9 = OP.clip_adam(c_grads, state.critic_params, state.critic_opt_state, LR,
                          target=state.target_critic_params, tau=TAU, kill=(h0, dz1, dz0, act_b), copy=cpi,
                          aux=info_sums, alf=al_in)
        new_c_params, new_c_opt, new_tgt, nb2, entropy, c_loss = r9[:6]
        if alf:
            new_log_alpha, new_al_opt, alpha_info = r9[6:9]

        # new critic on [obs, a_pi], 2 groups; min and its balanced gradient.  L1 stores M = (z > 0 ? W2 : 0)
        # and the ndz0 GEMM scales each row by dnq[b] (0 or -1/512 or -1/256: a power of two).
        nP = new_c_params["params"]
        xa = (obs_b, a_pi)
        nh0, nh1, nq = critic_forward([(nP, 0), (nP, 1)], [xa, xa], [True, True], "n", prec, epi="qpartm", b2=nb2)
        qmin = jnp.minimum(nq[0], nq[1])
        g = -(1.0 / B)
        dnq = jnp.stack([g * _balanced(nq[0], nq[1], qmin), g * _balanced(nq[1], nq[0], qmin)])

        # back to the action (summed over both critics) fused with the actor head backward
        W1n = [qn(nP, h, 1)["kernel"] for h in range(2)]
        ndz0 = back_mask(nh1, W1n, nh0, 0, "ndz0", prec, scale=dnq)
        own = K.one_ntile("ahead", A, K.mask_of(prec))
        (dhead,) = K.gg("nt", "ahead", [
            dict(a=(ndz0, j * B * H, H), b=(qn(nP, j, 0)["kernel"], O * H, H), M=B, N=A, K=H,
                 c=(0, 0, 2 * A)) for j in range(2)], [(B, 2 * A)], sumg=True, bsz=B, site="ahead",
            x=[(a_pi, 0), (noise2, 0), (std, 0), (als_raw, B * A), (alpha, 0)],
            kill=(nh0, nh1) if own else (), kmode=1 if own else 0, prec=prec, lsmax=lsmax)

        # actor body backward (obs rows only)
        (dz1a,) = K.gg("nt", "mask", [
            dict(a=(dhead, 0, 2 * A), b=(aP["Dense_2"]["kernel"], 0, A), M=B, N=H, K=A,
                 mask=(ah1, B * H, H), c=(0, 0, H)),
            dict(a=(dhead, A, 2 * A), b=(aP["Dense_3"]["kernel"], 0, A), M=B, N=H, K=A)],
            [(B, H)], sumg=True, site="dz1a", prec=prec)
        (dz0a,) = K.gg("nt", "mask", [
            dict(a=(dz1a, 0, H), b=(aP["Dense_1"]["kernel"], 0, H), M=B, N=H, K=H,
                 mask=(ah0, B * H, H), c=(0, 0, H))], [(B, H)], site="dz0a", prec=prec)
        dW2a, db2a, dW3a, db3a, dW1a, db1a, dW0a, db0a = K.gg("tn", "store", [
            dict(a=(ah1, B * H, H), b=(dhead, 0, 2 * A), M=H, N=A, K=B, c=(0, 0, A), cs=(1, 0)),
            dict(a=(ah1, B * H, H), b=(dhead, A, 2 * A), M=H, N=A, K=B, c=(2, 0, A), cs=(3, 0)),
            dict(a=(ah0, B * H, H), b=(dz1a, 0, H), M=H, N=H, K=B, c=(4, 0, H), cs=(5, 0)),
            dict(a=(obs_b, 0, O), b=(dz0a, 0, H), M=O_a, N=H, K=B, c=(6, 0, H), cs=(7, 0))],
            [(H, A), (A,), (H, A), (A,), (H, H), (H,), (O_a, H), (H,)], site="awg", prec=prec)
        a_grads = {"params": {
            "Dense_0": {"bias": db0a, "kernel": dW0a},
            "Dense_1": {"bias": db1a, "kernel": dW1a},
            "Dense_2": {"bias": db2a, "kernel": dW2a},
            "Dense_3": {"bias": db3a, "kernel": dW3a},
        }}

        # actor clip + Adam, temperature
        new_a_params, new_a_opt = OP.clip_adam(a_grads, state.actor_params, state.actor_opt_state, LR,
                                               kill=(ah0, ah1, dhead, dz1a, dz0a))
        if freeze:
            # no temperature step at all: log_alpha and its optimizer state pass through unchanged
            new_log_alpha, new_al_opt = state.aux_param, state.aux_opt_state
            alpha_info = jnp.exp(new_log_alpha)
        elif not alf:
            lp_sg = jax.lax.stop_gradient(lp)

            def alpha_loss_fn(log_a):
                return -jnp.mean(jnp.exp(log_a) * (lp_sg + te))
            _, al_grad = jax.value_and_grad(alpha_loss_fn)(state.aux_param)
            al_updates, new_al_opt = aux_opt.update(al_grad, state.aux_opt_state)
            new_log_alpha = optax.apply_updates(state.aux_param, al_updates)
            alpha_info = jnp.exp(new_log_alpha)

        new_state = state._replace(
            actor_params=new_a_params, critic_params=new_c_params,
            target_critic_params=new_tgt, aux_param=new_log_alpha,
            actor_opt_state=new_a_opt, critic_opt_state=new_c_opt,
            aux_opt_state=new_al_opt, grad_step=gs1, rng=rng)
        info = {'c_loss': c_loss, 'alpha': alpha_info, 'entropy': entropy}
        return new_state, info

    return update
