"""Run the verified OpenVLA entry with NVIDIA EGL PCI verification."""
import sys

from . import nvidia_egl, openvla_bridge, verified_openvla_readonly


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        return verified_openvla_readonly.main()
    with nvidia_egl.nvidia_mapping(openvla_bridge):
        verified_openvla_readonly.main()


if __name__ == "__main__":
    main()