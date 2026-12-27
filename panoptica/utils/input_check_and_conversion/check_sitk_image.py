# Annotations are lazy so that SimpleITK type references never need the package at
# import time (see the optional import below).
from __future__ import annotations

import numpy as np
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from panoptica.utils.input_check_and_conversion.input_data_type_checker import (
    _InputDataTypeChecker,
    _MissingOptionalPackage,
)

# Optional sitk import
sitk_spec = find_spec("SimpleITK")
if sitk_spec is not None:
    import SimpleITK as sitk
else:
    sitk = _MissingOptionalPackage("SimpleITK")  # type: ignore[assignment]

if TYPE_CHECKING:
    import SimpleITK as sitk


class SITKImageChecker(_InputDataTypeChecker):
    def __init__(self):
        super().__init__(
            supported_file_endings=[
                ".nii",
                ".nii.gz",
                ".mha",
                ".mhd",
                ".dcm",
                ".bmp",
                ".pic",
                ".gipl",
                ".gipl.gz",
                ".jpg",
                ".JPG",
                ".jpeg",
                ".JPEG",
                ".png",
                ".PNG",
                ".tiff",
                ".TIFF",
                ".tif",
                ".TIF",
                ".hdr",
                ".mnc",
                ".MNC",
                ".img",
                ".img.gz",
                ".vtk",
            ],
            required_package_names=["SimpleITK"],
        )
        self.threshold = 1e-5

    def load_image_from_path(self, image_path: str | Path) -> sitk.Image | None:
        try:
            image = sitk.ReadImage(image_path)
        except Exception as e:
            print(f"Error reading images: {e}")
            return None
        return image

    def sanity_check_images(
        self, prediction_image: sitk.Image, reference_image: sitk.Image, *args, **kwargs
    ) -> tuple[bool, str]:
        # assert correct datatype
        if not (
            isinstance(prediction_image, sitk.Image)
            and isinstance(reference_image, sitk.Image)
        ):
            raise TypeError("Input images must be of type sitk.Image")

        # dimensions need to be exact
        if prediction_image.GetDimension() != reference_image.GetDimension():
            return (
                False,
                f"Dimension Mismatch: {prediction_image.GetDimension()} vs {reference_image.GetDimension()}",
            )

        # size need to be exact
        if prediction_image.GetSize() != reference_image.GetSize():
            return (
                False,
                f"Size Mismatch: {prediction_image.GetSize()} vs {reference_image.GetSize()}",
            )

        # origin, direction, and spacing need to be "similar" enough
        # this is needed because different packages use different precisions for metadata
        if (
            np.array(prediction_image.GetOrigin())
            - np.array(reference_image.GetOrigin())
        ).sum() > self.threshold:
            return (
                False,
                f"Origin Mismatch: {prediction_image.GetOrigin()} vs {reference_image.GetOrigin()}",
            )

        if (
            np.array(prediction_image.GetSpacing())
            - np.array(reference_image.GetSpacing())
        ).sum() > self.threshold:
            return (
                False,
                f"Spacing Mismatch: {prediction_image.GetSpacing()} vs {reference_image.GetSpacing()}",
            )

        if (
            np.array(prediction_image.GetDirection())
            - np.array(reference_image.GetDirection())
        ).sum() > self.threshold:
            return (
                False,
                f"Direction Mismatch: {prediction_image.GetDirection()} vs {reference_image.GetDirection()}",
            )

        # check if the number of components is the same - this is needed for multi-channel or vector images
        if (
            prediction_image.GetNumberOfComponentsPerPixel()
            != reference_image.GetNumberOfComponentsPerPixel()
        ):
            return (
                False,
                f"Number of Components Mismatch: {prediction_image.GetNumberOfComponentsPerPixel()} vs {reference_image.GetNumberOfComponentsPerPixel()}",
            )

        return True, ""

    def convert_to_numpy_array(self, image: sitk.Image) -> np.ndarray:
        return sitk.GetArrayFromImage(image)

    def extract_metadata_from_image(self, image: sitk.Image) -> dict:
        # SimpleITK orders axes (x, y, z), but GetArrayFromImage returns (z, y, x),
        # so the spacing is reversed to match the axes of the converted array.
        metadata = {
            "voxelspacing": image.GetSpacing()[::-1],
        }
        return metadata
