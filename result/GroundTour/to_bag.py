#!/usr/bin/env python3
"""Convert raw Grand Tour Zarr data to one ROS1 bag.
Default: Hesai + STIM320 IMU. Livox LiDAR / IMU can be added with --sensors.
INPUT is a folder holding the sensor .tar files (searched recursively), an extracted
Zarr folder, or a single .tar. Requires ROS Noetic Python modules, numpy and Zarr v2.

Topics:
  /hesai/points  sensor_msgs/PointCloud2      per-point absolute time in seconds
  /livox/lidar   livox_ros_driver/CustomMsg   per-point offset_time in ns from header.stamp
  /livox/imu     sensor_msgs/Imu              linear acceleration in m/s^2 (as stored)
  /stim320/imu   sensor_msgs/Imu
"""
import argparse
import heapq
import io
import math
import shutil
import struct
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


# sensor key -> (Zarr group / tar name, default topic)
SENSORS = {
    'hesai': ('hesai_points', '/hesai/points'),
    'livox': ('livox_points', '/livox/lidar'),
    'livox_imu': ('livox_imu', '/livox/imu'),
    'stim320_imu': ('stim320_imu', '/stim320/imu'),
}

DEFAULT_SENSORS = ('hesai', 'stim320_imu')

# Same definition and MD5 as the livox_ros_driver headers used by faster-lio.
LIVOX_MD5 = 'e4d6829bdfe657cb6c21a746c86b21a6'
LIVOX_DEFINITION = """Header header
uint64 timebase
uint32 point_num
uint8  lidar_id
uint8[3]  rsvd
CustomPoint[] points
================================================================================
MSG: std_msgs/Header
uint32 seq
time stamp
string frame_id
================================================================================
MSG: livox_ros_driver/CustomPoint
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""
# Packed wire layout of CustomPoint (19 bytes).
LIVOX_POINT = np.dtype([('offset_time', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                        ('reflectivity', 'u1'), ('tag', 'u1'), ('line', 'u1')])


def unpack_tar(path, root):
    with tarfile.open(str(path), 'r:*') as archive:
        # Only extract regular files and directories; reject unsafe paths.
        for member in archive:
            dst = (root / member.name).resolve()
            if dst != root and root not in dst.parents:
                raise ValueError('Unsafe TAR path: ' + member.name)
            if member.isdir():
                dst.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, dst.open('wb') as out:
                    shutil.copyfileobj(src, out)
            else:
                raise ValueError('Unsupported TAR entry: ' + member.name)


@contextmanager
def extracted(source, sensors, work_dir=None):
    if source.is_dir():
        wanted = {SENSORS[k][0] + '.tar' for k in sensors}
        tars = sorted(p for p in source.rglob('*.tar') if p.name in wanted)
        if not tars:
            yield source
            return
    else:
        tars = [source]
    with tempfile.TemporaryDirectory(prefix='grandtour_zarr_', dir=work_dir) as tmp:
        root = Path(tmp).resolve()
        for path in tars:
            print('Extracting', path, flush=True)
            unpack_tar(path, root)
        yield root


def find_group(root, name, zarr):
    # Exact folder name: never picks up *_undistorted variants.
    candidates = [p.parent for p in root.rglob('.zgroup') if p.parent.name == name]
    if len(candidates) != 1:
        raise ValueError('Expected one Zarr group named {}, found: {}'.format(name, candidates))
    return zarr.open_group(str(candidates[0]), mode='r')


class BlockReader:
    """Sequential row access that decompresses each Zarr chunk only once."""

    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.size = array.chunks[0]
        self.start = None
        self.block = None

    def __getitem__(self, key):
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        start = i - i % self.size
        if start != self.start:
            self.block = self.array[start:start + self.size]
            self.start = start
        return self.block[(i - start,) + rest]


def pick(group, names):
    return next((name for name in names if name in group), None)


def scalar(value):
    a = np.asarray(value)
    if a.size != 1:
        raise ValueError('Expected a scalar, got ' + str(a.shape))
    return a.reshape(-1)[0].item()


def stamp_parts(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('Invalid frame timestamp: ' + str(value))
    sec = math.floor(value)
    nsec = round((value - sec) * 1e9)
    if nsec == 1000000000:
        sec += 1
        nsec = 0
    if sec > 0xffffffff:
        raise ValueError('Timestamp outside ROS1 time range; expected seconds')
    return sec, nsec


def point_vector(array, i, n):
    a = np.asarray(array[i, :n])
    if a.shape not in ((n,), (n, 1)):
        raise ValueError('Expected one scalar per point, got ' + str(a.shape))
    return a.reshape(n)


def point_layout(group, time_field, allow_missing_time):
    names = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    sources = {}
    for dst, aliases, dtype in [
        ('intensity', ('intensity', 'intensities', 'reflectivity'), '<f4'),
        ('ring', ('ring', 'rings'), '<u2'),
        (time_field, ('time', 'point_time', 'point_timestamp', 'point_timestamps'), '<f8'),
    ]:
        src = pick(group, aliases)
        if src is not None:
            names.append((dst, dtype))
            sources[dst] = src
        elif dst == time_field and not allow_missing_time:
            raise ValueError('No per-point time array found. Refusing to invent timestamps. '
                             'Use --allow-missing-time only for visualization.')
        else:
            print('WARNING: missing point field:', dst)
    return np.dtype(names, align=True), sources


def pack_frame(group, i, dtype, sources, time_field, frame_stamp):
    n = int(scalar(group['valid'][i]))
    if not 0 <= n <= group['points'].shape[1]:
        raise ValueError('Invalid point count at frame {}: {}'.format(i, n))
    xyz = np.asarray(group['points'][i, :n])
    if xyz.shape != (n, 3):
        raise ValueError('Expected XYZ shape (N,3), got ' + str(xyz.shape))
    # Keep original point order and all valid entries, including NaNs if present.
    data = np.zeros(n, dtype=dtype)
    for j, field in enumerate(('x', 'y', 'z')):
        data[field] = xyz[:, j]
    for dst, src in sources.items():
        values = point_vector(group[src], i, n)
        if dst == 'ring' and (not np.isfinite(values).all() or
                              np.any(values < 0) or np.any(values > 65535) or
                              np.any(values != np.floor(values))):
            raise ValueError('Invalid ring values at frame {}'.format(i))
        data[dst] = values
    if time_field in sources and n:
        times = data[time_field]
        # Hesai time is absolute seconds. Reject inconsistent encodings rather than guess.
        if not np.isfinite(times).all() or np.max(np.abs(times - frame_stamp)) > 2.0:
            raise ValueError('Frame {} has invalid point times or times >2 s from header. '
                             'Inspect the source time encoding; no automatic correction applied.'.format(i))
    return data


def hesai_stream(group, args, rospy, PointCloud2, PointField):
    """Validate the Hesai group and return (frame count, message generator)."""
    for key in ('points', 'valid', 'timestamp'):
        if key not in group:
            raise ValueError('Missing required array: ' + key)
    frame_id = args.frame_id or group.attrs.get('frame_id')
    if not frame_id:
        raise ValueError('Missing frame_id attribute; supply --frame-id')
    frames = group['points'].shape[0]
    if any(group[key].shape[0] != frames for key in ('valid', 'timestamp')):
        raise ValueError('Mismatched array lengths')
    dtype, sources = point_layout(group, args.time_field, args.allow_missing_time)
    for src in sources.values():
        if group[src].shape[:2] != group['points'].shape[:2]:
            raise ValueError('Unexpected point array shape: ' + src)
    ros_types = {('f', 4): PointField.FLOAT32, ('f', 8): PointField.FLOAT64,
                 ('u', 2): PointField.UINT16}
    fields = []
    for name in dtype.names:
        dt, offset = dtype.fields[name][:2]
        fields.append(PointField(name=name, offset=offset,
                                 datatype=ros_types[(dt.kind, dt.itemsize)], count=1))
    print('Hesai fields:', dtype.names, 'point_step:', dtype.itemsize, 'frame:', frame_id)

    def generate():
        readers = {k: BlockReader(group[k]) for k in ['points'] + list(sources.values())}
        readers['valid'] = group['valid'][:]
        stamps = group['timestamp'][:]
        for i in range(limit_of(frames, args.max_frames)):
            t = float(stamps[i])
            data = pack_frame(readers, i, dtype, sources, args.time_field, t)
            msg = PointCloud2()
            msg.header.seq = i
            msg.header.stamp = rospy.Time(*stamp_parts(t))
            msg.header.frame_id = str(frame_id)
            msg.height = 1
            msg.width = len(data)
            msg.fields = fields
            msg.is_bigendian = False
            msg.point_step = dtype.itemsize
            msg.row_step = msg.width * msg.point_step
            msg.is_dense = all(np.isfinite(data[k]).all() for k in ('x', 'y', 'z'))
            msg.data = data.tobytes()
            yield msg.header.stamp, msg, False

    return limit_of(frames, args.max_frames), generate()


def pack_livox(readers, i, stamp_ns):
    n = int(scalar(readers['valid'][i]))
    if not 0 <= n <= readers['points'].shape[1]:
        raise ValueError('Invalid point count at Livox frame {}: {}'.format(i, n))
    data = np.zeros(n, dtype=LIVOX_POINT)
    xyz = np.asarray(readers['points'][i, :n])
    for j, field in enumerate(('x', 'y', 'z')):
        data[field] = xyz[:, j]
    for dst, src in (('reflectivity', 'intensity'), ('tag', 'tag'), ('line', 'line')):
        values = point_vector(readers[src], i, n)
        if np.any(values < 0) or np.any(values > 255) or np.any(values != np.floor(values)):
            raise ValueError('Livox {} does not fit uint8 at frame {}'.format(src, i))
        data[dst] = values
    # Source point times are absolute nanoseconds (float64, ~256 ns resolution).
    offset = np.rint(np.asarray(point_vector(readers['time'], i, n))).astype(np.int64) - stamp_ns
    if n and (offset.min() < -1000 or offset.max() > 2000000000):
        raise ValueError('Livox frame {}: point times inconsistent with header; offsets [{}, {}] ns'
                         .format(i, offset.min(), offset.max()))
    data['offset_time'] = np.maximum(offset, 0)
    return data


def livox_stream(group, args, rospy, msg_class):
    for key in ('points', 'valid', 'timestamp', 'intensity', 'line', 'tag', 'time'):
        if key not in group:
            raise ValueError('Missing required Livox array: ' + key)
    frame_id = str(group.attrs.get('frame_id', 'livox_lidar')).encode()
    stamps = group['timestamp'][:]
    count = limit_of(len(stamps), args.max_frames)

    def generate():
        readers = {k: BlockReader(group[k]) for k in ('points', 'intensity', 'line', 'tag', 'time')}
        readers['valid'] = group['valid'][:]
        for i in range(count):
            sec, nsec = stamp_parts(stamps[i])
            stamp_ns = sec * 1000000000 + nsec
            data = pack_livox(readers, i, stamp_ns)
            # Serialise directly: building 20k Python point objects per frame is very slow.
            buf = io.BytesIO()
            buf.write(struct.pack('<IIII', i, sec, nsec, len(frame_id)))
            buf.write(frame_id)
            buf.write(struct.pack('<QIB3sI', stamp_ns, len(data), 0, b'\0\0\0', len(data)))
            buf.write(data.tobytes())
            raw = (msg_class._type, buf.getvalue(), msg_class._md5sum, msg_class)
            yield rospy.Time(sec, nsec), raw, True

    return count, generate()


def imu_stream(group, name, until, rospy, Imu):
    for key in ('timestamp', 'ang_vel', 'lin_acc'):
        if key not in group:
            raise ValueError('Missing required IMU array: {}/{}'.format(name, key))
    frame_id = str(group.attrs.get('frame_id', name))
    stamps = group['timestamp'][:]
    count = len(stamps) if until is None else int(np.searchsorted(stamps, until, side='right'))
    data = {key: group[key][:count] for key in
            ('ang_vel', 'lin_acc', 'orien', 'ang_vel_cov', 'lin_acc_cov', 'orien_cov')
            if key in group}
    if any(len(v) != count for v in data.values()):
        raise ValueError('Mismatched IMU array lengths: ' + name)
    # An all-zero quaternion means the sensor provides no orientation.
    has_orientation = 'orien' in data and bool(np.any(data['orien']))
    if has_orientation:
        raise ValueError(name + ' has orientation data; check its quaternion order before converting')

    def generate():
        for i in range(count):
            msg = Imu()
            msg.header.seq = i
            msg.header.stamp = rospy.Time(*stamp_parts(stamps[i]))
            msg.header.frame_id = frame_id
            for field, key in (('angular_velocity', 'ang_vel'), ('linear_acceleration', 'lin_acc')):
                v = getattr(msg, field)
                v.x, v.y, v.z = (float(a) for a in data[key][i])
            for field, key in (('angular_velocity_covariance', 'ang_vel_cov'),
                               ('linear_acceleration_covariance', 'lin_acc_cov')):
                if key in data:
                    setattr(msg, field, data[key][i].reshape(9).tolist())
            # ROS convention: -1 marks "no orientation estimate".
            msg.orientation_covariance = [-1.0] + [0.0] * 8
            yield msg.header.stamp, msg, False

    return count, generate()


def limit_of(frames, max_frames):
    return frames if max_frames is None else min(frames, max_frames)


def tagged(topic, stream):
    previous = None
    for stamp, msg, raw in stream:
        if previous is not None and stamp < previous:
            raise ValueError('Non-monotonic timestamp on ' + topic)
        previous = stamp
        yield stamp, topic, msg, raw


def convert(args):
    import zarr
    import rosbag
    import rospy
    import genpy.dynamic
    from sensor_msgs.msg import Imu, PointCloud2, PointField

    if args.output.exists() and not args.inspect:
        raise FileExistsError(str(args.output))
    livox_class = genpy.dynamic.generate_dynamic(
        'livox_ros_driver/CustomMsg', LIVOX_DEFINITION)['livox_ros_driver/CustomMsg']
    if livox_class._md5sum != LIVOX_MD5:
        raise RuntimeError('Livox message definition MD5 mismatch')
    # Extract next to the output by default; /tmp is often too small.
    work_dir = args.work_dir or args.output.resolve().parent
    work_dir.mkdir(parents=True, exist_ok=True)
    with extracted(args.input, args.sensors, work_dir) as root:
        groups = {k: find_group(root, SENSORS[k][0], zarr) for k in args.sensors}
        for key, group in groups.items():
            print('==', key, '| arrays:', sorted(group.array_keys()),
                  '| frame_id:', group.attrs.get('frame_id'), '| samples:', group['timestamp'].shape[0])
        if args.inspect:
            return
        topics = {k: SENSORS[k][1] for k in args.sensors}
        if 'hesai' in topics:
            topics['hesai'] = args.hesai_topic
        # With --max-frames, cut the IMUs shortly after the last converted LiDAR frame.
        until = None
        if args.max_frames is not None:
            ends = [groups[k]['timestamp'][limit_of(groups[k]['timestamp'].shape[0], args.max_frames) - 1]
                    for k in ('hesai', 'livox') if k in groups]
            until = max(ends) + 0.2 if ends else None
        streams, counts = [], {}
        for key, group in groups.items():
            if key == 'hesai':
                count, stream = hesai_stream(group, args, rospy, PointCloud2, PointField)
            elif key == 'livox':
                count, stream = livox_stream(group, args, rospy, livox_class)
            else:
                count, stream = imu_stream(group, key, until, rospy, Imu)
            counts[topics[key]] = count
            streams.append(tagged(topics[key], stream))
        # Only rename a completed bag; a failed conversion never looks complete.
        partial = args.output.with_name(args.output.name + '.partial')
        if partial.exists():
            raise FileExistsError(str(partial))
        written = dict.fromkeys(counts, 0)
        total = sum(counts.values())
        with rosbag.Bag(str(partial), 'w', compression=args.compression) as bag:
            # Interleave all sensors in time order.
            for n, (stamp, topic, msg, raw) in enumerate(
                    heapq.merge(*streams, key=lambda item: item[0]), 1):
                bag.write(topic, msg, t=stamp, raw=raw)
                written[topic] += 1
                if n % 50000 == 0 or n == total:
                    print('Messages: {}/{}'.format(n, total), flush=True)
        if written != counts:
            raise RuntimeError('Message count mismatch: {} != {}'.format(written, counts))
        partial.rename(args.output)
        print('Saved:', args.output, '|', written)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='folder with sensor .tar files, extracted folder, or one .tar')
    p.add_argument('output', type=Path, help='output ROS1 .bag')
    p.add_argument('--sensors', nargs='+', choices=list(SENSORS), default=list(DEFAULT_SENSORS),
                   help='sensors to convert (default: hesai stim320_imu)')
    p.add_argument('--compression', choices=('none', 'lz4', 'bz2'), default='none',
                   help='lossless bag chunk compression')
    p.add_argument('--hesai-topic', '--topic', default=SENSORS['hesai'][1])
    p.add_argument('--frame-id', help='override the Hesai Zarr frame_id')
    p.add_argument('--time-field', choices=('timestamp', 'time'), default='timestamp')
    p.add_argument('--allow-missing-time', action='store_true')
    p.add_argument('--work-dir', type=Path, help='temporary extraction directory (default: output folder)')
    p.add_argument('--max-frames', type=int, help='convert only the first N LiDAR frames')
    p.add_argument('--inspect', action='store_true', help='show Zarr layout without writing a bag')
    args = p.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        p.error('--max-frames must be positive')
    convert(args)


if __name__ == '__main__':
    main()
