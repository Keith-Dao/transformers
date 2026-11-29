"""This module contains the ANSI handler."""

import logging
from typing import TextIO

from transformers.utils import ansi


class ANSIHandler(logging.StreamHandler):
    """Logging handler to dynamically select a formatter based on whether the stream is ANSI compatible."""

    def __init__(
        self,
        styled_formatter: logging.Formatter,
        unstyled_formatter: logging.Formatter,
        stream: TextIO,
    ) -> None:
        """Initialises the ANSI handler.

        Args:
            styled_formatter:
                The formatter with ANSI styling. If the stream is ANSI compatible, this formatter is used.
            unstyled_formatter:
                The formatter without ANSI styling. If the stream is not ANSI compatible, this formatter is used.
            stream:
                The stream to emit log records to.
        """
        super().__init__(stream)

        self.formatter = styled_formatter if ansi.should_enable_for_stream(stream) else unstyled_formatter
