"""Record calibrated poses with python -m movement_automation.record_presets."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import config
from .robot_bridge import PRESETS, PRESETS_PATH, connected_follower, connected_leader, read_joints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("leader", "follower"), default="leader")
    parser.add_argument("--leader-port", default=config.LEADER_PORT)
    parser.add_argument("--leader-id", default="so101_leader", help="LeRobot calibration ID")
    parser.add_argument("--remote-ip", default=config.LEKIWI_IP)
    parser.add_argument("--output", type=Path, default=PRESETS_PATH)
    args = parser.parse_args()

    from_leader = args.source == "leader"
    connection = (connected_leader(args.leader_port, args.leader_id) if from_leader
                  else connected_follower(args.remote_ip))
    poses = {}
    with connection as device:
        read = device.get_action if from_leader else device.get_observation
        for name in PRESETS:
            input(f"Position the {args.source} for {name}, then press Enter to capture. ")
            poses[name] = read_joints(read(), leader=from_leader)
            print(f"{name} = {poses[name]}")

    # Replace only after all four captures and a complete write.
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(poses, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            tmp.replace(args.output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Saved four presets to {args.output.resolve()}")


if __name__ == "__main__":
    main()
