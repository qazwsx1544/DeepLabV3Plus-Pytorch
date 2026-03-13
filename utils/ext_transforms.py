import collections
import torchvision
import torch
import torchvision.transforms.functional as F
import random
import numbers
import numpy as np
from PIL import Image


#
#  Extended Transforms for Semantic Segmentation
#  All transforms support (img, lbl) or (img, lbl, depth) triplets.
#  Convention: (img, lbl, depth=None)
#  - Geometric transforms: applied to all three (RGB: bilinear, Depth: bilinear, Mask: nearest)
#  - Appearance transforms: applied only to img, depth passes through unchanged
#


class ExtCompose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, lbl, depth=None):
        for t in self.transforms:
            if depth is not None:
                img, lbl, depth = t(img, lbl, depth)
            else:
                img, lbl = t(img, lbl)
        if depth is not None:
            return img, lbl, depth
        return img, lbl

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += '    {0}'.format(t)
        format_string += '\n)'
        return format_string


class ExtCenterCrop(object):
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, img, lbl, depth=None):
        if depth is not None:
            return F.center_crop(img, self.size), F.center_crop(lbl, self.size), F.center_crop(depth, self.size)
        return F.center_crop(img, self.size), F.center_crop(lbl, self.size)

    def __repr__(self):
        return self.__class__.__name__ + '(size={0})'.format(self.size)


class ExtRandomScale(object):
    def __init__(self, scale_range, interpolation=Image.BILINEAR):
        self.scale_range = scale_range
        self.interpolation = interpolation

    def __call__(self, img, lbl, depth=None):
        assert img.size == lbl.size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        target_size = ( int(img.size[1]*scale), int(img.size[0]*scale) )
        img_out = F.resize(img, target_size, self.interpolation)
        lbl_out = F.resize(lbl, target_size, Image.NEAREST)
        if depth is not None:
            depth_out = F.resize(depth, target_size, Image.BILINEAR)
            return img_out, lbl_out, depth_out
        return img_out, lbl_out

    def __repr__(self):
        return self.__class__.__name__ + '(scale_range={0})'.format(self.scale_range)

class ExtScale(object):
    def __init__(self, scale, interpolation=Image.BILINEAR):
        self.scale = scale
        self.interpolation = interpolation

    def __call__(self, img, lbl, depth=None):
        assert img.size == lbl.size
        target_size = ( int(img.size[1]*self.scale), int(img.size[0]*self.scale) ) # (H, W)
        img_out = F.resize(img, target_size, self.interpolation)
        lbl_out = F.resize(lbl, target_size, Image.NEAREST)
        if depth is not None:
            depth_out = F.resize(depth, target_size, Image.BILINEAR)
            return img_out, lbl_out, depth_out
        return img_out, lbl_out

    def __repr__(self):
        return self.__class__.__name__ + '(scale={0})'.format(self.scale)


class ExtRandomRotation(object):
    def __init__(self, degrees, resample=False, expand=False, center=None):
        if isinstance(degrees, numbers.Number):
            if degrees < 0:
                raise ValueError("If degrees is a single number, it must be positive.")
            self.degrees = (-degrees, degrees)
        else:
            if len(degrees) != 2:
                raise ValueError("If degrees is a sequence, it must be of len 2.")
            self.degrees = degrees

        self.resample = resample
        self.expand = expand
        self.center = center

    @staticmethod
    def get_params(degrees):
        angle = random.uniform(degrees[0], degrees[1])
        return angle

    def __call__(self, img, lbl, depth=None):
        angle = self.get_params(self.degrees)
        img_out = F.rotate(img, angle, self.resample, self.expand, self.center)
        lbl_out = F.rotate(lbl, angle, self.resample, self.expand, self.center)
        if depth is not None:
            depth_out = F.rotate(depth, angle, self.resample, self.expand, self.center)
            return img_out, lbl_out, depth_out
        return img_out, lbl_out

    def __repr__(self):
        format_string = self.__class__.__name__ + '(degrees={0}'.format(self.degrees)
        format_string += ', resample={0}'.format(self.resample)
        format_string += ', expand={0}'.format(self.expand)
        if self.center is not None:
            format_string += ', center={0}'.format(self.center)
        format_string += ')'
        return format_string

class ExtRandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, lbl, depth=None):
        if random.random() < self.p:
            if depth is not None:
                return F.hflip(img), F.hflip(lbl), F.hflip(depth)
            return F.hflip(img), F.hflip(lbl)
        if depth is not None:
            return img, lbl, depth
        return img, lbl

    def __repr__(self):
        return self.__class__.__name__ + '(p={})'.format(self.p)


class ExtRandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, lbl, depth=None):
        if random.random() < self.p:
            if depth is not None:
                return F.vflip(img), F.vflip(lbl), F.vflip(depth)
            return F.vflip(img), F.vflip(lbl)
        if depth is not None:
            return img, lbl, depth
        return img, lbl

    def __repr__(self):
        return self.__class__.__name__ + '(p={})'.format(self.p)

class ExtPad(object):
    def __init__(self, diviser=32):
        self.diviser = diviser

    def __call__(self, img, lbl, depth=None):
        h, w = img.size
        ph = (h//32+1)*32 - h if h%32!=0 else 0
        pw = (w//32+1)*32 - w if w%32!=0 else 0
        padding = ( pw//2, pw-pw//2, ph//2, ph-ph//2)
        im = F.pad(img, padding)
        lbl = F.pad(lbl, padding)
        if depth is not None:
            depth = F.pad(depth, padding, fill=0)
            return im, lbl, depth
        return im, lbl

class ExtToTensor(object):
    """Convert PIL Images to tensors.
    RGB: (C, H, W) float in [0, 1] via F.to_tensor.
    Depth: (1, H, W) float32, values preserved as-is.
    Label: (H, W) uint8/long tensor.
    """
    def __init__(self, normalize=True, target_type='uint8'):
        self.normalize = normalize
        self.target_type = target_type

    def __call__(self, pic, lbl, depth=None):
        if self.normalize:
            pic_tensor = F.to_tensor(pic)
        else:
            pic_tensor = torch.from_numpy( np.array( pic, dtype=np.float32).transpose(2, 0, 1) )
        lbl_tensor = torch.from_numpy( np.array( lbl, dtype=self.target_type) )

        if depth is not None:
            depth_tensor = torch.from_numpy( np.array( depth, dtype=np.float32) )
            if depth_tensor.ndim == 2:
                depth_tensor = depth_tensor.unsqueeze(0)  # (1, H, W)
            return pic_tensor, lbl_tensor, depth_tensor
        return pic_tensor, lbl_tensor

    def __repr__(self):
        return self.__class__.__name__ + '()'

class ExtNormalize(object):
    """Normalize RGB tensor with ImageNet mean/std. Depth passes through unchanged."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor, lbl, depth=None):
        normalized = F.normalize(tensor, self.mean, self.std)
        if depth is not None:
            return normalized, lbl, depth
        return normalized, lbl

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


class ExtRandomCrop(object):
    def __init__(self, size, padding=0, pad_if_needed=False):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size
        self.padding = padding
        self.pad_if_needed = pad_if_needed

    @staticmethod
    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    def __call__(self, img, lbl, depth=None):
        assert img.size == lbl.size, 'size of img and lbl should be the same. %s, %s'%(img.size, lbl.size)
        if self.padding > 0:
            img = F.pad(img, self.padding)
            lbl = F.pad(lbl, self.padding)
            if depth is not None:
                depth = F.pad(depth, self.padding, fill=0)

        # pad the width if needed
        if self.pad_if_needed and img.size[0] < self.size[1]:
            pad_w = int((1 + self.size[1] - img.size[0]) / 2)
            img = F.pad(img, padding=pad_w)
            lbl = F.pad(lbl, padding=pad_w)
            if depth is not None:
                depth = F.pad(depth, padding=pad_w, fill=0)

        # pad the height if needed
        if self.pad_if_needed and img.size[1] < self.size[0]:
            pad_h = int((1 + self.size[0] - img.size[1]) / 2)
            img = F.pad(img, padding=pad_h)
            lbl = F.pad(lbl, padding=pad_h)
            if depth is not None:
                depth = F.pad(depth, padding=pad_h, fill=0)

        i, j, h, w = self.get_params(img, self.size)

        if depth is not None:
            return F.crop(img, i, j, h, w), F.crop(lbl, i, j, h, w), F.crop(depth, i, j, h, w)
        return F.crop(img, i, j, h, w), F.crop(lbl, i, j, h, w)

    def __repr__(self):
        return self.__class__.__name__ + '(size={0}, padding={1})'.format(self.size, self.padding)


class ExtResize(object):
    def __init__(self, size, interpolation=Image.BILINEAR):
        assert isinstance(size, int) or (isinstance(size, collections.Iterable) and len(size) == 2)
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img, lbl, depth=None):
        img_out = F.resize(img, self.size, self.interpolation)
        lbl_out = F.resize(lbl, self.size, Image.NEAREST)
        if depth is not None:
            depth_out = F.resize(depth, self.size, Image.BILINEAR)
            return img_out, lbl_out, depth_out
        return img_out, lbl_out

    def __repr__(self):
        return self.__class__.__name__ + '(size={0})'.format(self.size)

class ExtColorJitter(object):
    """Color jitter applied only to RGB. Depth passes through unchanged."""
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
        self.brightness = self._check_input(brightness, 'brightness')
        self.contrast = self._check_input(contrast, 'contrast')
        self.saturation = self._check_input(saturation, 'saturation')
        self.hue = self._check_input(hue, 'hue', center=0, bound=(-0.5, 0.5),
                                     clip_first_on_zero=False)

    def _check_input(self, value, name, center=1, bound=(0, float('inf')), clip_first_on_zero=True):
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError("If {} is a single number, it must be non negative.".format(name))
            value = [center - value, center + value]
            if clip_first_on_zero:
                value[0] = max(value[0], 0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            if not bound[0] <= value[0] <= value[1] <= bound[1]:
                raise ValueError("{} values should be between {}".format(name, bound))
        else:
            raise TypeError("{} should be a single number or a list/tuple with lenght 2.".format(name))

        if value[0] == value[1] == center:
            value = None
        return value

    @staticmethod
    def get_params(brightness, contrast, saturation, hue):
        transforms = []

        if brightness is not None:
            brightness_factor = random.uniform(brightness[0], brightness[1])
            transforms.append(Lambda(lambda img: F.adjust_brightness(img, brightness_factor)))

        if contrast is not None:
            contrast_factor = random.uniform(contrast[0], contrast[1])
            transforms.append(Lambda(lambda img: F.adjust_contrast(img, contrast_factor)))

        if saturation is not None:
            saturation_factor = random.uniform(saturation[0], saturation[1])
            transforms.append(Lambda(lambda img: F.adjust_saturation(img, saturation_factor)))

        if hue is not None:
            hue_factor = random.uniform(hue[0], hue[1])
            transforms.append(Lambda(lambda img: F.adjust_hue(img, hue_factor)))

        random.shuffle(transforms)
        transform = Compose(transforms)

        return transform

    def __call__(self, img, lbl, depth=None):
        transform = self.get_params(self.brightness, self.contrast,
                                    self.saturation, self.hue)
        if depth is not None:
            return transform(img), lbl, depth
        return transform(img), lbl

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        format_string += 'brightness={0}'.format(self.brightness)
        format_string += ', contrast={0}'.format(self.contrast)
        format_string += ', saturation={0}'.format(self.saturation)
        format_string += ', hue={0})'.format(self.hue)
        return format_string

class Lambda(object):
    def __init__(self, lambd):
        assert callable(lambd), repr(type(lambd).__name__) + " object is not callable"
        self.lambd = lambd

    def __call__(self, img):
        return self.lambd(img)

    def __repr__(self):
        return self.__class__.__name__ + '()'


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += '    {0}'.format(t)
        format_string += '\n)'
        return format_string
