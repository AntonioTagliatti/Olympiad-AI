# Archived v1 configs

The YAML files in `v1-colab/` are the exact configs used for the original
Colab runs (A100/H100), kept unchanged as a record of what produced the
checkpoints and evaluation reports on Drive. They target the v1 code, which
is preserved at the git tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab).

They are **not** read by the current package. The equivalent v2 configs are
`configs/base.yaml` + `configs/runs/*.yaml`; see `docs/experiments.md` for the
mapping and for the few places where v1 configs disagree with each other.
