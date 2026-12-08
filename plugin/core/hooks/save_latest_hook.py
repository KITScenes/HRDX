import os
import os.path as osp
import shutil

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class SaveLatestCheckpointHook(Hook):
    """``latest.pth`` in the work dir, pointing at the newest checkpoint, as mmcv 1.x's runner kept it (the docs and
    tools use it). After HRDX's hook of the same name; mmengine has no ``after_save_checkpoint`` point, so it
    follows the CheckpointHook's ``last_ckpt`` after every iteration and at the end of training. A relative
    symlink like mmcv 1.x's, a copy where symlinks are not possible."""

    priority = 'VERY_LOW'  # after the CheckpointHook

    def __init__(self):
        self._linked = None

    def _update(self, runner):
        if runner.rank != 0:
            return
        last = runner.message_hub.get_info('last_ckpt', None)
        if not isinstance(last, str) or last == self._linked or not osp.isfile(last):
            return
        latest = osp.join(runner.work_dir, 'latest.pth')
        if osp.lexists(latest):
            os.remove(latest)
        try:
            os.symlink(osp.relpath(last, runner.work_dir), latest)
        except OSError:
            shutil.copy2(last, latest)
        self._linked = last

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        self._update(runner)

    def after_train(self, runner):
        self._update(runner)
