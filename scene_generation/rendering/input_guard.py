import errno
import hashlib
import stat
import time
from pathlib import Path

from common import atomic_json


INFRASTRUCTURE_ERRNOS = {
    errno.ENOENT, errno.ESTALE, errno.EIO, errno.ENOSPC, errno.EDQUOT,
    errno.EACCES, errno.EROFS, errno.ENOTDIR, errno.ETIMEDOUT,
}


def infrastructure_error(error):
    return isinstance(error, OSError) and error.errno in INFRASTRUCTURE_ERRNOS


def require_job_inputs(job):
    for key in ('layout', 'shell', 'scene_meta', 'catalog'):
        path = Path(job[key])
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EIO, 'render input is not a regular file', str(path))
        with path.open('rb') as handle:
            if not handle.read(1):
                raise OSError(errno.EIO, 'render input is empty', str(path))
        expected = job.get('input_sha256', {}).get(key)
        if not expected:
            raise ValueError('New render job lacks frozen input hash: ' + key)
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError('Frozen render input changed: ' + str(path))


def pause_shared_queue(root, owner, error, context):
    report = {'reason': 'shared_input_or_storage_unavailable', 'owner': owner,
              'error': str(error), 'errno': getattr(error, 'errno', None),
              'context': context, 'unix': time.time(), 'automatic_resume': False}
    stop = Path(root) / '_runtime/STOP'
    try:
        if not stop.exists():
            atomic_json(stop, report)
        atomic_json(Path(root) / '_stats/input_guard_last_pause.json', report)
    except OSError as write_error:
        report['pause_write_error'] = str(write_error)
    print('[infrastructure-pause] ' + str(report), flush=True)
    return report
