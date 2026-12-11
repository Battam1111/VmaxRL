"""Engine version -- goes into every manifest and every RunReport (CORE_API section 6).

Bump rules:
  MAJOR  the AlgoAdapter / EnvAdapter / ArtifactSink contract changed (adapters must be ported)
  MINOR  a new capability that old adapters keep working under
  PATCH  a scheduling / IO / reporting change that cannot move a trained number
A change that CAN move a trained number is never a PATCH, whatever its size.
"""
ENGINE_VERSION = "core-v1.22.0"

# Provenance of the numeric path this engine reproduces.  The tier-1 gate compares against
# fast2/train_fc2.py; these are the md5s that gate was last run against.
REFERENCE_CODE_MD5 = {
    "bench_algos.py": "96c595a4f2946e1dbb2636c79b2c8e68",
    "fast2/train_fc2.py": "b745db005c7aec0bd5e4968aa8bed365",
    "eval_bench.py": "f1e62fdf40d96c451dbb6f27412a00b6",
}
