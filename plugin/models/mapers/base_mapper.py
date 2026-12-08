from abc import ABCMeta, abstractmethod
from collections import OrderedDict

import torch
import torch.nn as nn
from plugin.utils.fp16_utils import auto_fp16
from mmengine.logging import print_log
from mmengine.model import BaseDataPreprocessor
from mmengine.utils import is_list_of

from mmengine.logging import MMLogger
from mmdet3d.registry import MODELS as MMDET3D_MODELS

MAPPERS = MMDET3D_MODELS

class BaseMapper(nn.Module, metaclass=ABCMeta):
    """Base class for mappers."""

    def __init__(self):
        super(BaseMapper, self).__init__()
        self.fp16_enabled = False

    @property
    def with_neck(self):
        """bool: whether the detector has a neck"""
        return hasattr(self, 'neck') and self.neck is not None

    # TODO: these properties need to be carefully handled
    # for both single stage & two stage detectors
    @property
    def with_shared_head(self):
        """bool: whether the detector has a shared head in the RoI Head"""
        return hasattr(self, 'roi_head') and self.roi_head.with_shared_head

    @property
    def with_bbox(self):
        """bool: whether the detector has a bbox head"""
        return ((hasattr(self, 'roi_head') and self.roi_head.with_bbox)
                or (hasattr(self, 'bbox_head') and self.bbox_head is not None))

    @property
    def with_mask(self):
        """bool: whether the detector has a mask head"""
        return ((hasattr(self, 'roi_head') and self.roi_head.with_mask)
                or (hasattr(self, 'mask_head') and self.mask_head is not None))

    #@abstractmethod
    def extract_feat(self, imgs):
        """Extract features from images."""
        pass

    def forward_train(self, *args, **kwargs):
        pass

    #@abstractmethod
    def simple_test(self, img, img_metas, **kwargs):
        pass

    #@abstractmethod
    def aug_test(self, imgs, img_metas, **kwargs):
        """Test function with test time augmentation."""
        pass

    def init_weights(self, pretrained=None):
        """Initialize the weights in detector.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        if pretrained is not None:
            logger = MMLogger.get_current_instance()
            print_log(f'load model from: {pretrained}', logger=logger)

    def forward_test(self, *args, **kwargs):
        """
        Args:
        """
        if True:
            self.simple_test()
        else:
            self.aug_test()

    # @auto_fp16(apply_to=('img', ))
    def forward(self, *args, return_loss=True, **kwargs):
        """Calls either :func:`forward_train` or :func:`forward_test` depending
        on whether ``return_loss`` is ``True``.

        Note this setting will change the expected inputs. When
        ``return_loss=True``, img and img_meta are single-nested (i.e. Tensor
        and List[dict]), and when ``resturn_loss=False``, img and img_meta
        should be double nested (i.e.  List[Tensor], List[List[dict]]), with
        the outer list indicating test time augmentations.
        """
        if return_loss:
            return self.forward_train(*args, **kwargs)
        else:
            kwargs.pop('rescale')
            return self.forward_test(*args, **kwargs)

    def train_step(self, data, optim_wrapper):
        """One training iteration as mmengine runs it without a launcher (single process, single GPU): the same steps
        as ``MMDistributedDataParallel.train_step``, which is used under ``tools/dist_train.sh``.

        Returns:
            dict: the parsed losses for logging.
        """
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, training=True)
            losses = self(**data, mode='loss')
        parsed_loss, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(parsed_loss)
        return log_vars

    def to(self, *args, **kwargs):
        """Also move the data preprocessor's target device, as mmengine's ``BaseModel.to`` does: without a DDP
        wrapper nothing else brings the inputs to the model's device."""
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self._set_device(torch.device(device))
        return super().to(*args, **kwargs)

    def cuda(self, device=None):
        if device is None or isinstance(device, int):
            device = torch.device('cuda', index=device)
        self._set_device(torch.device(device))
        return super().cuda(device)

    def cpu(self):
        self._set_device(torch.device('cpu'))
        return super().cpu()

    def _set_device(self, device):
        def apply_fn(module):
            if isinstance(module, BaseDataPreprocessor):
                module._device = device
        self.apply(apply_fn)

    def parse_losses(self, losses):
        """Parse the raw outputs (losses) from the network."""

        if isinstance(losses, tuple):
            assert len(losses) == 3
            loss, log_vars, _ = losses
            if not isinstance(loss, torch.Tensor):
                loss = torch.tensor(loss, dtype=torch.float32, device=next(self.parameters()).device)
            log_vars_tensor = OrderedDict()
            for name, value in log_vars.items():
                if isinstance(value, torch.Tensor):
                    log_vars_tensor[name] = value.to(loss.device)
                else:
                    log_vars_tensor[name] = torch.tensor(
                        value, dtype=torch.float32, device=loss.device)
            log_vars_tensor['loss'] = loss
            return loss, log_vars_tensor

        if isinstance(losses, dict):
            log_vars = []
            for loss_name, loss_value in losses.items():
                if isinstance(loss_value, torch.Tensor):
                    log_vars.append([loss_name, loss_value.mean()])
                elif is_list_of(loss_value, torch.Tensor):
                    log_vars.append(
                        [loss_name,
                         sum(_loss.mean() for _loss in loss_value)])
                else:
                    raise TypeError(
                        f'{loss_name} is not a tensor or list of tensors')

            loss = sum(value for key, value in log_vars if 'loss' in key)
            log_vars.insert(0, ['loss', loss])
            log_vars = OrderedDict(log_vars)
            return loss, log_vars

        raise TypeError('Unsupported losses type for parsing.')

    def val_step(self, data, optimizer):
        """The iteration step during validation.

        This method shares the same signature as :func:`train_step`, but used
        during val epochs. Note that the evaluation after training epochs is
        not implemented with this method, but an evaluation hook.
        """
        loss, log_vars, num_samples = self(**data)
        
        outputs = dict(
            loss=loss, log_vars=log_vars, num_samples=num_samples)

        return outputs

    def show_result(self,
                    **kwargs):
        img = None
        return img
