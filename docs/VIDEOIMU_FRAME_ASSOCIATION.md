# VideoIMUCapture MP4 frame association

The metadata auditor (src/import_videoimu_metadata.py) preserves Camera2 frame
metadata and IMU samples. This stage associates those camera records with
decoded frames from the paired MP4 and checks timestamp consistency.

## Why frame-number matching is justified

The upstream VideoIMUCapture Android implementation increments an encoded
output-frame counter when it writes each non-empty H.264 sample to the MP4.
It queues that counter together with the encoder presentation timestamp in
microseconds. Its recording writer joins this record to Camera2 frame metadata
when encoder_time_us * 1000 and camera_frame_time_ns differ by no more than
10,000 ns, then stores the encoded counter as VideoFrameMetaData.frame_number.
The upstream calibration converter also seeks the decoded video by ordinal
frame index and compares it to this frame_number.

Therefore, for the exact original paired MP4, frame_number is the primary
decoded-frame index. This is stronger than estimating frame indices from
nominal FPS or matching timestamps with a nearest-neighbour guess.

## Run

First produce the metadata audit:

    python -m src.import_videoimu_metadata --protobuf capture/video_meta.pb3 --output work/videoimu_metadata.json

Then associate it with the original, untrimmed MP4:

    python -m src.associate_videoimu_frames --metadata-report work/videoimu_metadata.json --video capture/video_recording.mp4 --output work/videoimu_frame_association.json

The command requires FFmpeg's ffprobe executable. It reads decoded video
presentation timestamps, maps each protobuf frame_number directly to the
same decoded frame index, estimates a constant clock-origin offset, and
reports residual timing error. The default residual tolerance is 2 ms and can
be adjusted with --max-timing-residual-ms.

## Interpretation and safety

- Missing protobuf metadata for a decoded frame is reported; no metadata is
  fabricated or interpolated.
- Duplicate, negative, out-of-range, or non-monotonic frame numbers are fatal.
- MP4 presentation timestamps must be finite and strictly increasing.
- The paired MP4 must be the original file. Trimming, re-encoding, dropped or
  inserted frames invalidate ordinal frame identity and require a separate
  verified remapping step.
- The PTS check removes one constant clock offset. It can detect drift or
  irregular timestamp disagreement, but does not estimate camera-to-IMU time
  offset or camera/IMU extrinsic calibration.
- A successful timing audit does not produce camera poses and is not proof of
  metric accuracy. The IMU remains raw calibrated sensor evidence until bias,
  gravity, time offset, and sensor extrinsics are handled by a dedicated
  estimator.

## Upstream behavior references

- VideoEncoderCore.java: increments the frame counter after each encoded
  sample is written and records the corresponding presentation timestamp.
- RecordingWriter.java: joins the timestamp record to Camera2 frame metadata
  with a 10,000 ns tolerance and writes the encoded counter to frame metadata.
- calibration/data2rosbag.py: reads the MP4 sequentially and associates
  frames by comparing decoded frame index to protobuf frame_number.
