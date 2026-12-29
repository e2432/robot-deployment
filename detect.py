"""Test Grounding DINO + SAM on images and real RGB cameras without robot control."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from grounded_sam import GroundedSAM, prompts_from_instruction
from prepare_models import DEFAULT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int, help="OpenCV camera index, e.g. 0")
    source.add_argument("--realsense", action="store_true", help="Intel RealSense color stream")
    parser.add_argument("--serial", help="Optional RealSense serial number")
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--target", help="One English object phrase")
    query.add_argument("--instruction", help="LIBERO pick-and-place instruction")
    query.add_argument("--labels", nargs="+", help="One quoted phrase per object type")
    parser.add_argument("--destination", help="Optional second query with --target")
    parser.add_argument("--models", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--max-per-prompt", type=int, default=3)
    parser.add_argument("--frames", type=int, default=1, help="0 for continuous preview")
    parser.add_argument("--warmup", type=int, default=5, help="Discard initial camera frames")
    parser.add_argument("--show", action="store_true", help="Press q or Esc to stop")
    parser.add_argument("--output", type=Path, help="New directory for images, masks and logs")
    args = parser.parse_args(argv)
    if args.destination is not None and args.target is None:
        parser.error("--destination requires --target")
    if args.serial and not args.realsense:
        parser.error("--serial requires --realsense")
    if args.image and args.frames != 1:
        parser.error("An image is processed exactly once")
    if args.frames < 0 or args.warmup < 0 or (args.camera is not None and args.camera < 0):
        parser.error("Frame counts and camera index must be nonnegative")
    if args.frames == 0 and (not args.show or args.output):
        parser.error("Continuous mode requires --show and no --output. Use a finite count to save.")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new directory.")
    if args.instruction is not None:
        try:
            prompts = prompts_from_instruction(args.instruction)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.labels:
        prompts = {f"label_{i}": text for i, text in enumerate(args.labels)}
    else:
        prompts = {"target": args.target}
        if args.destination is not None:
            prompts["destination"] = args.destination
    for text in prompts.values():
        if not text.strip(" .") or not text.isascii() or not text.isprintable():
            parser.error("Use nonempty English phrases, e.g. 'black bowl'")
    return args, prompts


@contextmanager
def frame_source(args):
    """Yield a callable returning a BGR image, always releasing the source."""
    if args.image:
        image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {args.image}")
        yield lambda: image
    elif args.realsense:
        import pyrealsense2 as rs

        stream, config = rs.pipeline(), rs.config()
        if args.serial:
            config.enable_device(args.serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        stream.start(config)
        try:
            def read():
                color = stream.wait_for_frames(5000).get_color_frame()
                if not color:
                    raise RuntimeError("Missing RealSense color frame")
                return np.asanyarray(color.get_data()).copy()
            yield read
        finally:
            stream.stop()
    else:
        camera = cv2.VideoCapture(args.camera)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Cannot open camera {args.camera}")
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            def read():
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera read failed")
                return frame
            yield read
        finally:
            camera.release()


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data.tofile(path)


def report_frame(frame, items, prompts, index, elapsed, output=None):
    overlay = frame.copy()
    colors = [(0, 190, 255), (100, 220, 50), (255, 130, 60), (190, 80, 230)]
    palette = {role: colors[i % len(colors)] for i, role in enumerate(prompts)}
    prefix = f"{index:05d}"
    rows = []
    for number, item in enumerate(items):
        color = palette[item.role]
        mask_file = None
        if item.mask is not None:
            overlay[item.mask] = 0.55 * overlay[item.mask] + 0.45 * np.array(color)
            if output:
                mask_file = f"{prefix}_mask_{number:02d}.png"
                write_png(output / mask_file, item.mask.astype(np.uint8) * 255)
        x0, y0, x1, y1 = map(int, item.box)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
        label = f"{number} {item.prompt} {item.score:.2f}"
        if item.mask is None:
            label += " box only"
        origin = (x0, max(18, y0 - 5))
        cv2.putText(overlay, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(overlay, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1)
        rows.append(dict(role=item.role, prompt=item.prompt, score=item.score,
                         box_xyxy=item.box, mask_file=mask_file, sam_pred_iou=item.sam_pred_iou,
                         sam_box_overlap=item.sam_box_overlap, mask_quality=item.mask_quality,
                         mask_pixels=int(item.mask.sum()) if item.mask is not None else 0))
    if not items:
        cv2.putText(overlay, "No detection", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
    record = dict(frame=index, width=frame.shape[1], height=frame.shape[0],
                  inference_ms=round(elapsed * 1000, 2), detections=rows)
    line = json.dumps(record, allow_nan=False)
    if output:
        write_png(output / f"{prefix}_input.png", frame)
        write_png(output / f"{prefix}_overlay.png", overlay)
        with (output / "frames.jsonl").open("a", encoding="utf-8") as stream:
            print(line, file=stream)
    print(line, flush=True)
    return overlay


def run(args, prompts, model):
    count = 0
    boxes, masks = Counter(), Counter()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        config = dict(vars(args), prompts=prompts, actual_device=model.device)
        (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2),
                                                  encoding="utf-8")
    try:
        with frame_source(args) as read:
            if not args.image:
                for _ in range(args.warmup):
                    read()
            while args.frames == 0 or count < args.frames:
                frame = read()
                start = time.perf_counter()
                items = model.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), prompts)
                elapsed = time.perf_counter() - start
                overlay = report_frame(frame, items, prompts, count, elapsed, args.output)
                boxes.update({i.role for i in items})
                masks.update({i.role for i in items if i.mask is not None})
                count += 1
                if args.show:
                    cv2.imshow("Grounding DINO + SAM", overlay)
                    if cv2.waitKey(0 if args.frames == 1 else 1) & 255 in (27, ord("q")):
                        break
    finally:
        if args.show:
            cv2.destroyAllWindows()
    summary = dict(frames=count, prompts={
        role: dict(phrase=text, box_frames=boxes[role], mask_frames=masks[role])
        for role, text in prompts.items()})
    if args.output:
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    args, prompts = parse_args()
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model = GroundedSAM(args.models, device=args.device, box_threshold=args.box_threshold,
                        text_threshold=args.text_threshold, max_per_prompt=args.max_per_prompt)
    run(args, prompts, model)
