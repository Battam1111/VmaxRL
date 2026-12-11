# The task logic below (observation, reward, reset) transcribes dm_control's suite/dog.py:
# Copyright 2020 The dm_control Authors.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License.  You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the
# License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.  See the License for the specific language governing
# permissions and limitations under the License.
#
# ORIGIN.  https://github.com/google-deepmind/dm_control, dm_control/suite/dog.py (last
# changed by commit 2af59a1c7b2cba1d26086f153e59d7061f51ce50, 2023-06-08, which only replaced
# np.product with np.prod), dm_control/suite/dog.xml (last changed by commit
# f71c077d23c3072c484cd6f6077834841d91fac8, 2020-08-13) and dm_control/suite/dog_assets/
# (last changed by commit 20048acdaa077de1c85c61a46ea6f576c56659e7, 2022-11-28); read at
# commit c22ec28159c541c8c6b6546cd56d41dcaf7fb33b.  The model and its assets are NOT carried
# in this package (the 169 files the model reads are 17.8 MB); they are read from a dm_control
# checkout or install, see suite_dir().  The port to mujoco_playground's MJX environment interface was written for
# the August 2026 campaign (experiment E54) and is carried here unchanged in its arithmetic.
"""vmaxrl.envs_dog -- the dm_control dog (stand / walk / run) on MJX, as playground tasks.

THE THREE TASKS, AND THEIR DMC NAMES.  The playground family names its dm_control tasks the
way mujoco_playground does (CamelCase domain + task: CheetahRun, HumanoidWalk), so:

    DogStand  =  dm_control dog-stand   (move speed 0)
    DogWalk   =  dm_control dog-walk    (move speed 1 m/s)
    DogRun    =  dm_control dog-run     (move speed 9 m/s)

Observation 223, action 38 (native [-1, 1]), episode length 1000 at ctrl_dt 0.015.  As in
dm_control the task never terminates (done is a NaN guard only); the engine owns the time
limit, exactly as for every other playground dm_control task.  dm_control's dog-trot (speed 3)
and dog-fetch are not registered.

HOW THEY ARE REGISTERED.  Explicitly, by the library and nowhere else: envs.register()
registers the playground family, and the family's own table (envs.PlaygroundEnv.DOG_TASKS,
which is TASKS below) names these three ids.  When the adapter is asked for one of them it
calls install(), which adds the three constructors to mujoco_playground's dm_control suite
(its public register_environment), and only then hands the id to the bench's make_env, which
loads it like any native playground id.  Nothing depends on PYTHONPATH, a sitecustomize or an
import side effect (docs/CONTRACT.md section 2).  `import vmaxrl.envs_dog` itself imports
neither jax, mujoco nor mujoco_playground: mujoco_playground downloads mujoco_menagerie on its
first import, and that must happen only when a dog is actually built.

WHERE THE MODEL COMES FROM.  suite_dir(): the directory named by GRID_DMC_SUITE_DIR (the same
deployment-path convention as GRID_BENCH_DIR), else the `suite` directory of an installed
dm_control package, else a FileNotFoundError that says how to get one.  The files the model
reads are checked against ASSET_DIGEST before anything is built, so a different dm_control
revision is refused instead of silently giving a different dog.  The adapted model is built
in memory (the asset directory is never written to).

WHAT THE PORT CHANGES, FOR MJX (from the E54 port; every remaining collision pair is one MJX
supports):
  1. ball, target, walls and their cameras removed (dm_control does the same for
     stand/walk/trot/run); floor size 150.
  2. all 15 box geoms (the 11 collision boxes and the 4 contact-free hand and foot anchors)
     become ellipsoids with the same half-extents (MJX has no ellipsoid-box or cylinder-box
     collision); the feet keep their spheres and capsules.
  3. teeth self-collision off (tooth_primitive contype = conaffinity = 0).
"""
import functools
import hashlib
import importlib.util
import os
import xml.etree.ElementTree as ET

import numpy as np

SUITE_DIR_ENV = "GRID_DMC_SUITE_DIR"

# library id -> (dm_control name, move speed).  Speeds are dm_control dog.py's constants.
WALK_SPEED = 1.0
RUN_SPEED = 9.0
TASKS = {
    "DogStand": ("dog-stand", 0.0),
    "DogWalk": ("dog-walk", WALK_SPEED),
    "DogRun": ("dog-run", RUN_SPEED),
}

UPSTREAM_REPO = "https://github.com/google-deepmind/dm_control"
UPSTREAM_COMMIT = "c22ec28159c541c8c6b6546cd56d41dcaf7fb33b"
# md5 over every file the model reads (dog.xml, its three includes, the meshes, the skin and
# the textures it names): asset_digest() below.  dog.xml alone is c6b3fcff97c025b356e2ee4d2d6c314c.
ASSET_DIGEST = "eb90e82f92080dca8c2a6cdebe1fdc7f"

# dm_control suite/dog.py constants (transcribed).
_STAND_HEIGHT_FRACTION = 0.9
_MAX_UPRIGHT_ANGLE = 30
_MIN_UPRIGHT_COSINE = float(np.cos(np.deg2rad(_MAX_UPRIGHT_ANGLE)))

_HOW_TO_GET = (
    "The dog model is not shipped with vmaxrl.  Point %s at the `suite` directory of a "
    "dm_control checkout (the one holding dog.xml, dog_assets/ and common/), for example\n"
    "    git clone %s && git -C dm_control checkout %s\n"
    "    export %s=$PWD/dm_control/dm_control/suite\n"
    "or install a dm_control whose suite carries the same files." % (
        SUITE_DIR_ENV, UPSTREAM_REPO, UPSTREAM_COMMIT[:12], SUITE_DIR_ENV))


def suite_dir():
    """The dm_control suite directory the dog is read from (see the module docstring)."""
    d = os.environ.get(SUITE_DIR_ENV)
    if d:
        if not os.path.isfile(os.path.join(d, "dog.xml")):
            raise FileNotFoundError("%s=%r has no dog.xml.\n%s" % (SUITE_DIR_ENV, d, _HOW_TO_GET))
        return os.path.abspath(d)
    # find_spec on a top-level name locates the package without importing it.
    spec = importlib.util.find_spec("dm_control")
    for root in (spec.submodule_search_locations or []) if spec is not None else []:
        cand = os.path.join(root, "suite")
        if os.path.isfile(os.path.join(cand, "dog.xml")):
            return os.path.abspath(cand)
    raise FileNotFoundError("dm_control's dog.xml was not found (%s is unset and no installed "
                            "dm_control carries it).\n%s" % (SUITE_DIR_ENV, _HOW_TO_GET))


def asset_files(suite):
    """Every file dog.xml reads, relative to `suite`, sorted."""
    root = ET.parse(os.path.join(suite, "dog.xml")).getroot()
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "") if comp is not None else ""
    texdir = comp.get("texturedir", "") if comp is not None else ""
    files = {"dog.xml"}
    for el in root.iter("include"):
        files.add(os.path.normpath(el.get("file")))
    for tag, base in (("mesh", meshdir), ("skin", meshdir), ("texture", texdir)):
        for el in root.iter(tag):
            if el.get("file"):
                files.add(os.path.normpath(os.path.join(base, el.get("file"))))
    return sorted(files)


def asset_digest(suite):
    """md5 over one line per file of asset_files(), in that order: the relative path, a NUL
    byte, the file's md5 in hex and a newline."""
    h = hashlib.md5()
    for rel in asset_files(suite):
        with open(os.path.join(suite, rel), "rb") as f:
            h.update(("%s\0%s\n" % (rel, hashlib.md5(f.read()).hexdigest())).encode())
    return h.hexdigest()


def check_assets(suite):
    got = asset_digest(suite)
    if got != ASSET_DIGEST:
        raise ValueError(
            "the dog model files under %s are not the ones this port was checked against "
            "(asset digest %s, expected %s, dm_control commit %s).\n%s"
            % (suite, got, ASSET_DIGEST, UPSTREAM_COMMIT, _HOW_TO_GET))


def adapted_xml(suite):
    """dog.xml with the three MJX adaptations above, as a string whose paths are absolute
    (so it loads with MjModel.from_xml_string without writing next to the assets)."""
    tree = ET.parse(os.path.join(suite, "dog.xml"))
    root = tree.getroot()
    parent = {c: p for p in root.iter() for c in p}

    def remove(tag, name):
        for el in list(root.iter(tag)):
            if el.get("name") == name and el in parent:
                parent[el].remove(el)
                return

    # dm_control make_model(remove_ball=True): drop ball/target/walls + their cams.
    for tag, name in [("body", "ball"), ("geom", "target"), ("camera", "ball"),
                      ("camera", "head"), ("geom", "wall_px"), ("geom", "wall_nx"),
                      ("geom", "wall_py"), ("geom", "wall_ny")]:
        remove(tag, name)
    for g in root.iter("geom"):
        if g.get("name") == "floor":
            g.set("size", "150 150 .1")
        if g.get("type") == "box":                 # box half-extents -> ellipsoid semi-axes
            g.set("type", "ellipsoid")
        if g.get("class") == "tooth_primitive":     # fetch-only; off for locomotion
            g.set("contype", "0")
            g.set("conaffinity", "0")
    comp = root.find("compiler")
    for attr in ("meshdir", "texturedir"):
        comp.set(attr, os.path.join(suite, comp.get(attr, "")))
    for el in root.iter("include"):
        el.set("file", os.path.normpath(os.path.join(suite, el.get("file"))))
    return ET.tostring(root, encoding="unicode")


@functools.lru_cache(maxsize=None)
def _impl():
    """Build the environment class.  Deferred: it subclasses mujoco_playground's MjxEnv, and
    importing mujoco_playground is the expensive, possibly downloading step."""
    import jax
    import jax.numpy as jp
    from ml_collections import config_dict
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src import reward

    def default_config():
        return config_dict.create(
            ctrl_dt=0.015,   # dm_control dog _CONTROL_TIMESTEP
            sim_dt=0.005,    # dog.xml timestep -> n_substeps = 3
            episode_length=1000,   # 15s / 0.015
            action_repeat=1,
            vision=False,
        )

    class Dog(mjx_env.MjxEnv):
        """dm_control Dog on MJX.  move_speed=0 -> Stand, else Move."""

        def __init__(self, move_speed, config=None, config_overrides=None):
            super().__init__(config if config is not None else default_config(),
                             config_overrides)
            if self._config.vision:
                raise NotImplementedError("Vision not implemented for Dog.")
            self._move_speed = float(move_speed)
            suite = suite_dir()
            check_assets(suite)
            self._xml_path = os.path.join(suite, "dog.xml")
            self._mj_model = mujoco.MjModel.from_xml_string(adapted_xml(suite))
            self._mj_model.opt.timestep = self.sim_dt
            self._mjx_model = mjx.put_model(self._mj_model)
            self._post_init()

        def _post_init(self):
            m = self._mj_model
            hinge = m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE
            self._hinge_qpos = jp.asarray(m.jnt_qposadr[hinge])   # 73 -> qpos indices
            self._hinge_dof = jp.asarray(m.jnt_dofadr[hinge])     # 73 -> qvel indices
            self._torso_id = m.body("torso").id
            self._pelvis_id = m.body("pelvis").id
            self._skull_id = m.body("skull").id
            # default-pose stand thresholds + body weight (dm_control initialize_episode).
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            heights = np.array([d.xpos[self._torso_id, 2], d.xpos[self._pelvis_id, 2]])
            # numpy, not jax: reward.tolerance branches in Python on its bounds and margin.
            self._stand_height = np.asarray(heights * _STAND_HEIGHT_FRACTION, dtype=np.float64)
            self._body_weight = float(-m.opt.gravity[2] * m.body_subtreemass[self._torso_id])
            self._ctrl_lo = jp.asarray(m.actuator_ctrlrange[:, 0])
            self._ctrl_hi = jp.asarray(m.actuator_ctrlrange[:, 1])
            self._nu = m.nu
            self._nv = m.nv

        # ---- observation components (mirror dm_control Physics) ----
        def _sensor(self, data, name):
            return mjx_env.get_sensor_data(self._mj_model, data, name)

        def _joint_angles(self, data):
            return data.qpos[self._hinge_qpos]

        def _joint_velocities(self, data):
            return data.qvel[self._hinge_dof]

        def _torso_pelvis_height(self, data):
            return jp.array([data.xpos[self._torso_id, 2], data.xpos[self._pelvis_id, 2]])

        def _z_projection(self, data):
            # third row (z axis) of the skull / torso / pelvis orientation -> (3, 3).
            return jp.stack([data.xmat[self._skull_id, 2],
                             data.xmat[self._torso_id, 2],
                             data.xmat[self._pelvis_id, 2]])

        def _upright(self, data):
            return self._z_projection(data)[:, 2]

        def _torso_com_velocity(self, data):
            v = self._sensor(data, "torso_linvel")            # subtreelinvel, world frame
            return v @ data.xmat[self._torso_id]              # -> torso frame

        def _com_forward_velocity(self, data):
            return self._torso_com_velocity(data)[0]

        def _inertial(self, data):
            return jp.concatenate([self._sensor(data, "accelerometer"),
                                   self._sensor(data, "velocimeter"),
                                   self._sensor(data, "gyro")])            # 9

        def _foot_forces(self, data):
            return jp.concatenate([self._sensor(data, n)
                                   for n in ("foot_L", "foot_R", "hand_L", "hand_R")])  # 12

        def _touch(self, data):
            return jp.concatenate([self._sensor(data, n)
                                   for n in ("palm_L", "palm_R", "sole_L", "sole_R")])  # 4

        def _get_obs(self, data, info=None):
            del info
            return jp.concatenate([
                self._joint_angles(data),          # 73
                self._joint_velocities(data),      # 73
                self._torso_pelvis_height(data),   # 2
                self._z_projection(data).ravel(),  # 9
                self._torso_com_velocity(data),    # 3
                self._inertial(data),              # 9
                self._foot_forces(data),           # 12
                self._touch(data),                 # 4
                data.act,                          # 38 (filtered actuator state)
            ])                                     # 223

        # ---- reward (dm_control Stand / Move, product of factors) ----
        def _reward_factors(self, data):
            tph = self._torso_pelvis_height(data)
            torso = reward.tolerance(tph[0], bounds=(self._stand_height[0], float("inf")),
                                     margin=self._stand_height[0])
            pelvis = reward.tolerance(tph[1], bounds=(self._stand_height[1], float("inf")),
                                      margin=self._stand_height[1])
            upright = reward.tolerance(self._upright(data),
                                       bounds=(_MIN_UPRIGHT_COSINE, float("inf")),
                                       sigmoid="linear", margin=_MIN_UPRIGHT_COSINE + 1,
                                       value_at_margin=0)               # (3,)
            touch = reward.tolerance(self._touch(data).sum(),
                                     bounds=(self._body_weight, float("inf")),
                                     margin=self._body_weight, sigmoid="linear",
                                     value_at_margin=0.9)
            factors = jp.concatenate([jp.atleast_1d(torso), jp.atleast_1d(pelvis),
                                      jp.atleast_1d(upright).ravel(), jp.atleast_1d(touch)])
            if self._move_speed > 0.0:
                speed_margin = max(1.0, self._move_speed)
                fwd = reward.tolerance(self._com_forward_velocity(data),
                                       bounds=(self._move_speed, 2 * self._move_speed),
                                       margin=speed_margin, value_at_margin=0, sigmoid="linear")
                fwd = (4 * fwd + 1) / 5
                factors = jp.concatenate([factors, jp.atleast_1d(fwd)])
            return factors

        def _get_reward(self, data):
            return jp.prod(self._reward_factors(data))

        # ---- reset / step ----
        def reset(self, rng):
            rng, r_az, r_v, r_act = jax.random.split(rng, 4)
            qpos = self._mjx_model.qpos0
            # random heading (root quaternion, wxyz at qpos[3:7]).
            az = jax.random.uniform(r_az, (), minval=0.0, maxval=2 * jp.pi)
            quat = jp.array([jp.cos(az / 2), 0.0, 0.0, jp.sin(az / 2)])
            qpos = qpos.at[3:7].set(quat)
            # random root planar velocities vx, vy (qvel[0], [1]) and yaw (qvel[5]) = 2 * randn.
            rv = 2.0 * jax.random.normal(r_v, (3,))
            qvel = jp.zeros((self._nv,)).at[jp.array([0, 1, 5])].set(rv)
            # random actuator activation states within ctrlrange.
            act = jax.random.uniform(r_act, (self._nu,), minval=self._ctrl_lo,
                                     maxval=self._ctrl_hi)
            data = mjx_env.init(self._mjx_model, qpos=qpos, qvel=qvel, act=act)
            metrics = {"reward/product": jp.zeros(())}
            info = {"rng": rng}
            obs = self._get_obs(data, info)
            return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

        def step(self, state, action):
            data = mjx_env.step(self._mjx_model, state.data, action, self.n_substeps)
            rew = self._get_reward(data)
            obs = self._get_obs(data, state.info)
            done = (jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()).astype(float)
            state.metrics["reward/product"] = rew
            return mjx_env.State(data, obs, rew, done, state.metrics, state.info)

        @property
        def xml_path(self):
            return self._xml_path

        @property
        def action_size(self):
            return self._mjx_model.nu

        @property
        def mj_model(self):
            return self._mj_model

        @property
        def mjx_model(self):
            return self._mjx_model

    return Dog, default_config


def default_config():
    return _impl()[1]()


def make(env_id, config=None, config_overrides=None):
    """Build one dog task directly (the playground family goes through install())."""
    _, speed = TASKS[env_id]
    return _impl()[0](speed, config=config, config_overrides=config_overrides)


def install():
    """Add the three dog tasks to mujoco_playground's dm_control suite, through its public
    register_environment.  Idempotent; returns the ids."""
    from mujoco_playground._src import dm_control_suite as suite
    dog, cfg = _impl()
    for env_id, (_, speed) in TASKS.items():
        suite.register_environment(env_id, functools.partial(dog, speed), cfg)
    return list(TASKS)
