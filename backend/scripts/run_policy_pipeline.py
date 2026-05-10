"""Run multiple policies sequentially with a single robot connection.

Used for long-horizon task composition: each policy handles one short-horizon
sub-task. The robot stays connected and torque-enabled across ALL stages so the
end-state of stage N is the start-state of stage N+1.

Invocation (built by backend/api/inference.py):
    python run_policy_pipeline.py \
        --robot-type so101_follower \
        --robot-port /dev/tty.usbmodem... \
        --robot-id my_follower \
        --cameras '{"front_cam": {"type": "opencv", ...}}' \
        --stages '[{"policy_path": "user/policy1", "repo_id": "user/eval1", "num_episodes": 1, "task": "...", "episode_time_s": 30}, ...]' \
        --fps 30 \
        --display-data
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def build_robot(robot_type: str, port: str | None, left_port: str | None,
                right_port: str | None, robot_id: str | None,
                cameras_cfg: dict, max_relative_target: float | None = None):
    """Instantiate the correct RobotConfig and return a Robot object."""
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    cameras = {
        name: OpenCVCameraConfig(
            index_or_path=cfg["index_or_path"],
            width=cfg["width"],
            height=cfg["height"],
            fps=cfg["fps"],
        )
        for name, cfg in cameras_cfg.items()
    }

    if robot_type in ("so101_follower", "so100_follower"):
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        robot_cfg = SOFollowerRobotConfig(
            port=port,
            cameras=cameras,
            id=robot_id,
            max_relative_target=max_relative_target,
        )
    elif robot_type in ("bi_so101_follower", "bi_so_follower"):
        from lerobot.robots.so_follower.config_so_follower import SOFollowerConfig
        from lerobot.robots.bi_so_follower.config_bi_so_follower import BiSOFollowerConfig
        robot_cfg = BiSOFollowerConfig(
            left_arm_config=SOFollowerConfig(
                port=left_port, cameras=cameras,
                max_relative_target=max_relative_target,
            ),
            right_arm_config=SOFollowerConfig(
                port=right_port, cameras={},
                max_relative_target=max_relative_target,
            ),
            id=robot_id,
        )
    else:
        raise ValueError(f"Unsupported robot type for pipeline: {robot_type}")

    from lerobot.robots.utils import make_robot_from_config
    return make_robot_from_config(robot_cfg)


def run_stage(
    robot,
    stage: dict,
    fps: int,
    display_data: bool,
    reset_time_s: int = 5,
):
    """Run all episodes for one pipeline stage without disconnecting the robot."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.pipeline_features import (
        aggregate_pipeline_dataset_features,
        create_initial_features,
    )
    from lerobot.datasets.utils import combine_feature_dicts
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.processor import make_default_processors
    from lerobot.processor.rename_processor import rename_stats
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.utils.control_utils import init_keyboard_listener
    from lerobot.utils.utils import log_say

    policy_path: str = stage["policy_path"]
    repo_id: str = stage["repo_id"]
    num_episodes: int = stage["num_episodes"]
    task: str = stage["task"]
    episode_time_s: int = stage["episode_time_s"]

    logger.info("=== Stage: %s | policy: %s | episodes: %d ===", repo_id, policy_path, num_episodes)

    # Build processor pipelines (robot-side, not policy-side)
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    # Derive dataset feature schema from robot capabilities
    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        ),
    )

    # Create a fresh dataset for this stage
    dataset = LeRobotDataset.create(
        repo_id,
        fps,
        robot_type=robot.name,
        features=dataset_features,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=4 * max(len(robot.cameras) if hasattr(robot, "cameras") else 1, 1),
        streaming_encoding=True,
        encoder_threads=2,
    )

    # Load policy for this stage
    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_path,
        dataset_stats=rename_stats(dataset.meta.stats, {}),
        preprocessor_overrides={
            "device_processor": {"device": policy_cfg.device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )

    listener, events = init_keyboard_listener()

    try:
        from lerobot.datasets.video_utils import VideoEncodingManager
        with VideoEncodingManager(dataset):
            for ep_idx in range(num_episodes):
                log_say(f"Pipeline stage {repo_id} — episode {ep_idx + 1}/{num_episodes}", play_sounds=False)
                logger.info("Recording episode %d / %d", ep_idx + 1, num_episodes)

                record_loop(
                    robot=robot,
                    events=events,
                    fps=fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    dataset=dataset,
                    control_time_s=episode_time_s,
                    single_task=task,
                    display_data=display_data,
                )
                dataset.save_episode()

                # Short reset between episodes within a stage (NOT between stages)
                if ep_idx < num_episodes - 1 and not events.get("stop_recording"):
                    logger.info("Brief reset between episodes (%ds)...", reset_time_s)
                    record_loop(
                        robot=robot,
                        events=events,
                        fps=fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        control_time_s=reset_time_s,
                        single_task=task,
                        display_data=display_data,
                    )
    finally:
        if listener:
            listener.stop()

    logger.info("Finalizing dataset %s...", repo_id)
    dataset.finalize()
    dataset.push_to_hub()
    logger.info("Stage %s complete.", repo_id)


def main():
    import signal

    parser = argparse.ArgumentParser(description="Run chained policy pipeline")
    parser.add_argument("--robot-type", required=True)
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-left-port", default=None)
    parser.add_argument("--robot-right-port", default=None)
    parser.add_argument("--robot-id", default=None)
    parser.add_argument("--cameras", required=True, type=json.loads,
                        help="JSON dict of camera configs")
    parser.add_argument("--stages", required=True, type=json.loads,
                        help="JSON list of stage dicts")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--display-data", action="store_true")
    parser.add_argument("--max-relative-target", type=float, default=None,
                        help="Cap on degrees-per-step per joint (None = uncapped)")
    args = parser.parse_args()

    if not args.stages:
        logger.error("No stages provided.")
        sys.exit(1)

    logger.info(
        "Building robot: %s  max_relative_target=%s",
        args.robot_type,
        args.max_relative_target if args.max_relative_target is not None else "uncapped",
    )
    robot = build_robot(
        robot_type=args.robot_type,
        port=args.robot_port,
        left_port=args.robot_left_port,
        right_port=args.robot_right_port,
        robot_id=args.robot_id,
        cameras_cfg=args.cameras,
        max_relative_target=args.max_relative_target,
    )

    # Convert SIGTERM into KeyboardInterrupt so the finally block below always
    # runs robot.disconnect() even when the backend kills this process.
    def _sigterm_handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm_handler)

    completed_stages = 0
    interrupted = False
    try:
        logger.info("Connecting robot...")
        robot.connect()
        for i, stage in enumerate(args.stages):
            logger.info("Starting stage %d / %d", i + 1, len(args.stages))
            run_stage(
                robot=robot,
                stage=stage,
                fps=args.fps,
                display_data=args.display_data,
            )
            completed_stages += 1
            if i < len(args.stages) - 1:
                logger.info(
                    "Stage %d complete — robot staying connected, starting stage %d immediately.",
                    i + 1, i + 2,
                )
    except KeyboardInterrupt:
        interrupted = True
        logger.info("Pipeline interrupted after %d / %d stages.", completed_stages, len(args.stages))
    finally:
        logger.info("Disconnecting robot.")
        robot.disconnect()

    if not interrupted:
        logger.info("Pipeline complete: %d stages finished.", completed_stages)
    print("Exiting")


if __name__ == "__main__":
    main()