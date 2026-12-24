import csv
from mathutils import Matrix, Quaternion

DEVICE_RGB = Matrix([
    [0.9960600290429797, -0.04388682089218443, 0.07706079090481517, -0.007530096566173914],
    [0.08210934462025632, 0.7846879598800616, -0.6144288902267692, -0.01090854984158026],
    [-0.03350334414547755, 0.6183354692812344, 0.7851998302087344, -0.003598063315542823],
    [0.0, 0.0, 0.0, 1.0],
])
PORTRAIT90 = Matrix(((0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))


def calibrated_meta(csv_path):
    frames = []
    with csv_path.open() as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            rotation = Quaternion(tuple(float(row[f'q{axis}_world_device']) for axis in 'wxyz')).normalized()
            device = rotation.to_matrix().to_4x4()
            device.translation = tuple(float(row[f't{axis}_world_device']) for axis in 'xyz')
            pose = device @ DEVICE_RGB @ PORTRAIT90
            frames.append({'frame_name': f'rgb_{index:07d}', 'transform_matrix': [list(r) for r in pose]})
    if not frames:
        raise ValueError(f'Empty raw trajectory: {csv_path}')
    return {'frames': frames, 'camera_model': 'PINHOLE', 'camera_convention': 'opencv',
            'w': 704, 'h': 704, 'fl_x': 297.6375381033778, 'fl_y': 297.6375381033778,
            'cx': 351.5, 'cy': 351.5, 'pose_source': 'original_csv_with_official_ase_rgb_calibration',
            'raw_trajectory': str(csv_path)}
