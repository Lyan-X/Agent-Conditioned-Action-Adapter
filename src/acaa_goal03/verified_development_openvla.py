"""Run only the registered development context split on OpenVLA-OFT."""
import argparse
import sys

from . import development_context, nvidia_egl, openvla_bridge, verified_openvla
from . import verified_openvla_nvidia, verified_openvla_readonly


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        return verified_openvla.main()
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--arm", required=True)
    p.add_argument("--exclusion-evidence")
    p.add_argument("--feasibility-evidence")
    args, _ = p.parse_known_args()
    if args.arm not in ("CAPTURE", "U", "F", "T", "C", "G", "G+"):
        raise ValueError("Only development context arms are supported")
    if args.exclusion_evidence or args.feasibility_evidence:
        raise ValueError("Locked evaluation evidence is not accepted here")
    with development_context.development_scope():
        if args.arm == "CAPTURE":
            with nvidia_egl.nvidia_mapping(openvla_bridge), verified_openvla_readonly.guarded_storage(openvla_bridge):
                return verified_openvla.main()
        return verified_openvla_nvidia.main()


if __name__ == "__main__":
    main()