import argparse
import sys
from pathlib import Path

from app.application import synthetic_data_application, view_labels
from scene.scene_settings import scene_settings

project_folder = Path(__file__).resolve().parent


def parse_arguments():
    parser = argparse.ArgumentParser(description="synthetic furniture scenes with detection, segmentation and depth labels")
    parser.add_argument("--generate", type=int, default=0, help="write this many scenes to the dataset folder, then exit")
    parser.add_argument("--output", default=str(project_folder / "dataset"), help="dataset folder")
    parser.add_argument("--screenshot", default="", help="save one screenshot of the window to this path, then exit")
    parser.add_argument("--view", default=view_labels[0], choices=view_labels, help="preview tab shown in the screenshot")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_folder = Path(arguments.output).expanduser().resolve()
    command = ["python", Path(sys.argv[0]).name, *sys.argv[1:]]
    application = synthetic_data_application(scene_settings(), output_folder, command, arguments.generate, arguments.screenshot, arguments.view)
    application.run()


if __name__ == "__main__":
    main()
