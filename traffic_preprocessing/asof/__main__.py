"""Verify the upstream package and reconstruct its processor; no raw download."""
import argparse
from .handoff import verify_training_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("verify",), default="verify")
    parser.add_argument("--skip-local-cache-audit", action="store_true")
    args = parser.parse_args()
    verify_training_package(audit_local=not args.skip_local_cache_audit)


if __name__ == "__main__":
    main()
