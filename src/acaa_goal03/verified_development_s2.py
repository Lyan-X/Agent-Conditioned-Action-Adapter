"""Generate real Fast-RUA language for the registered development split."""
import sys

from . import context_s2, development_context, nvidia_egl, openvla_bridge, verified_context_s2


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        return context_s2.main()
    original = context_s2.validate_manifest
    context_s2.validate_manifest = development_context.validate_development_manifest
    try:
        with nvidia_egl.nvidia_mapping(openvla_bridge), verified_context_s2.guarded_storage(context_s2):
            return context_s2.main()
    finally:
        context_s2.validate_manifest = original


if __name__ == "__main__":
    main()