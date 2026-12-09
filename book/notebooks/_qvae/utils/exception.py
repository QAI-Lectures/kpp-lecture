# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import builtins
from .logging import get_logger
logger = get_logger(__name__)

class Error(Exception):

    def __init__(self, cls: str, msg: str) -> None:
        super(Error, self).__init__()
        logger.error('%s: %s.', cls, msg)

class ArgumentError(Error):

    def __init__(self, error: str) -> None:
        super(ArgumentError, self).__init__('ArgumentError', error)

class BuildError(Error):

    def __init__(self, error: str) -> None:
        super(BuildError, self).__init__('BuildError', error)

class SizeError(Error):

    def __init__(self, error: str) -> None:
        super(SizeError, self).__init__('SizeError', error)

class TypeError(Error, builtins.TypeError):

    def __init__(self, error: str) -> None:
        super(TypeError, self).__init__('TypeError', error)

class ValueError(Error, builtins.ValueError):

    def __init__(self, error: str) -> None:
        super(ValueError, self).__init__('ValueError', error)
