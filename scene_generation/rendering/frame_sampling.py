from __future__ import annotations

import argparse

DEFAULT_FRAME_DIVISOR = 3


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def add_frame_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--frames', type=positive_int, default=None,
                       help='Explicit legacy fixed-count override (capped by trajectory length).')
    group.add_argument('--frame-divisor', type=positive_int, default=None,
                       help='Uniformly select ceil(trajectory length / divisor) frames; default: 3.')


def policy_from_args(args):
    if args.frames is not None:
        return {'mode': 'fixed', 'requested_frames': args.frames}
    return {'mode': 'sequence_fraction', 'divisor': args.frame_divisor or DEFAULT_FRAME_DIVISOR}


def policy_from_settings(settings):
    policy = settings.get('frame_sampling')
    if policy:
        if policy['mode'] == 'sequence_fraction':
            return {'mode': 'sequence_fraction', 'divisor': int(policy['divisor'])}
        return {'mode': 'fixed', 'requested_frames': int(policy['requested_frames'])}
    return {'mode': 'fixed', 'requested_frames': int(settings['frames'])}


def frame_count(total, policy):
    if total <= 0:
        raise ValueError('scene_meta has no trajectory frames')
    if policy['mode'] == 'sequence_fraction':
        divisor = int(policy['divisor'])
        if divisor <= 0:
            raise ValueError('frame divisor must be positive')
        return (total + divisor - 1) // divisor
    if policy['mode'] != 'fixed':
        raise ValueError('unknown frame sampling mode')
    requested = int(policy['requested_frames'])
    if requested <= 0:
        raise ValueError('requested frames must be positive')
    return min(total, requested)


def uniform_frame_indices(total, requested):
    if total <= 0 or requested <= 0:
        raise ValueError('trajectory length and requested count must be positive')
    count = min(total, requested)
    if count == 1:
        return [total // 2]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def sampling_plan(total, policy):
    count = frame_count(total, policy)
    return dict(policy, trajectory_frames=total, frame_count=count,
                rounding='ceil' if policy['mode'] == 'sequence_fraction' else 'cap_to_trajectory'), uniform_frame_indices(total, count)


def renderer_frame_arguments(settings):
    policy = policy_from_settings(settings)
    if policy['mode'] == 'sequence_fraction':
        return ['--frame-divisor', str(policy['divisor'])]
    return ['--frames', str(policy['requested_frames'])]


def validator_frame_arguments(job):
    policy = policy_from_settings(job['settings'])
    if policy['mode'] == 'sequence_fraction':
        return ['--frame-divisor', str(policy['divisor']), '--scene-meta', job['scene_meta']]
    return []
