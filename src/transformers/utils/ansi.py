"""This module contains ANSI escape sequences."""

import enum
import logging
import os
import re
import sys
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from typing import TextIO

logger = logging.getLogger(__name__)

ESCAPE_CODE = "\x1b"
END_SEQUENCE_CHARACTER = "m"
OPTION_SEPARATOR = ";"


class Style(enum.IntEnum):
    """ANSI escape sequence style codes."""

    RESET_ALL = 0
    BOLD = 1
    FAINT = 2
    ITALIC = 3
    UNDERLINE = 4
    STRIKETHROUGH = 9
    RESET_BOLD = 21
    RESET_FAINT = 22
    RESET_ITALIC = 23
    RESET_UNDERLINE = 24
    RESET_STRIKETHROUGH = 29


class ForegroundColour(enum.IntEnum):
    """ANSI escape sequence foreground colour codes."""

    BLACK = 30
    RED = 31
    GREEN = 32
    YELLOW = 33
    BLUE = 34
    MAGENTA = 35
    CYAN = 36
    WHITE = 37
    RESET = 39


class BackgroundColour(enum.IntEnum):
    """ANSI escape sequence background colour codes."""

    BLACK = 40
    RED = 41
    GREEN = 42
    YELLOW = 43
    BLUE = 44
    MAGENTA = 45
    CYAN = 46
    WHITE = 47
    RESET = 49


class Colour(enum.Enum):
    """Available ANSI colours."""

    BLACK = enum.auto()
    RED = enum.auto()
    GREEN = enum.auto()
    YELLOW = enum.auto()
    BLUE = enum.auto()
    MAGENTA = enum.auto()
    CYAN = enum.auto()
    WHITE = enum.auto()
    RESET = enum.auto()

    class UsageError(TypeError):
        """Raised when attempting to use the colour enum without converting."""

        def __init__(self) -> None:
            """Initialise the usage error exception."""
            super().__init__(
                f"{Colour.__name__} cannot be used. Access foreground or background enums with "
                f"{Colour.foreground.__name__} or {Colour.background.__name__} respectively.",
            )

    @override
    def __str__(self) -> str:
        raise Colour.UsageError

    @override
    @property
    def value(self) -> None:
        raise Colour.UsageError

    @property
    def foreground(self) -> ForegroundColour:
        """The foreground colour."""
        return getattr(ForegroundColour, self.name)

    @property
    def background(self) -> BackgroundColour:
        """The background colour."""
        return getattr(BackgroundColour, self.name)


def make_sequence(*attributes: Style | ForegroundColour | BackgroundColour) -> str:
    """Creates the ANSI sequence with the given attributes.

    Colliding styles are not handled and is up to the terminal to determine how to resolve it.

    Args:
        attributes:
            The styles to apply.

    Returns:
        The equivalent ANSI escape sequence with the provided attributes.
    """
    codes = OPTION_SEPARATOR.join(str(code) for code in attributes)
    return f"{ESCAPE_CODE}[{codes}{END_SEQUENCE_CHARACTER}"


_STYLE_OPTION_CODES = "|".join(str(x.value) for x in [*Style, *ForegroundColour, *BackgroundColour])

ANSI_SEQUENCE_REGEX = re.compile(
    rf"^{ESCAPE_CODE}\["
    f"(?:(?:{_STYLE_OPTION_CODES})(?:;|(?={END_SEQUENCE_CHARACTER})))*"
    f"{END_SEQUENCE_CHARACTER}$",
)


def is_valid_style_sequence(sequence: str) -> bool:
    """Checks if a given ANSI escape sequence is a valid style sequence.

    Args:
        sequence:
            The sequence to validate.

    Returns:
        True if sequence is a string and a valid styling sequence, else false.
    """
    return isinstance(sequence, str) and ANSI_SEQUENCE_REGEX.match(sequence) is not None


def should_enable_for_stream(stream: TextIO) -> bool:
    """Checks if ANSI escape sequences should be enabled for the given stream.

    This check does not definitively check whether a stream supports ANSI escape sequences.

    Args:
        stream:
            The stream to check.

    Returns:
        True if ANSI escape sequences should be enabled, else False.
    """

    def check(stream: TextIO) -> tuple[bool, str]:
        """Checks if ANSI escape sequences should be enabled for the given stream.

        This check does not definitively check whether a stream supports ANSI escape sequences.

        Args:
            stream:
                The stream to check.

        Returns:
            A tuple with:
                - True if ANSI escape sequences should be enabled, else False.
                - Reason for enabling or disabling.
        """
        if os.environ.get("NO_COLOR"):
            return False, 'Environment variable "NO_COLOR" was set to false.'

        if os.environ.get("TERM") == "dumb":
            return False, 'Environment variable "TERM" was set to "dumb".'

        if os.environ.get("FORCE_COLOR"):
            return True, 'Environment variable "FORCE_COLOR" was set to true.'

        if not stream.isatty():
            return False, "isatty check returned false."

        if (
            sys.platform == "win32"
            and "ANSICON" not in os.environ
            and "ENABLE_VIRTUAL_TERMINAL_PROCESSING" not in os.environ
        ):
            return False, 'Neither environment variables "ANSICON" nor "ENABLE_VIRTUAL_TERMINAL_PROCESSING" were set.'

        return True, "All checks passed."

    should_enable, reason = check(stream)

    enable_message = "Enabling ANSI escape sequences for %(stream)r. %(reason)s"
    disable_message = "Disabling ANSI escape sequences for %(stream)r. %(reason)s"

    context = {"stream": stream.name, "reason": reason}
    logger.debug(enable_message if should_enable else disable_message, context)

    return should_enable
