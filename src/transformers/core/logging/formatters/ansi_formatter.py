"""This module contains the ANSI formatter."""

import logging
import re
from typing import Any, ClassVar, Literal

from transformers.utils import ansi

logger = logging.getLogger(__name__)


def _make_ansi_option_to_enum(
    reset_symbol: str,
) -> dict[str, ansi.BackgroundColour | ansi.ForegroundColour | ansi.Style]:
    """Creates the mapping from ANSI options to its respective enum.

    Args:
        reset_symbol:
            The symbol to use for resetting options.

    Returns:
        A mapping from an ANSI string option to its respective enum.
    """

    def make_style_name(style: ansi.Style) -> str:
        """Creates the string name for the ANSI style.

        Args:
            style:
                The ANSI style to convert.

        Returns:
            The string name of the ANSI style option.
        """
        name = style.name.lower()
        return name.replace("reset_", reset_symbol)

    def make_colour_name(
        colour: ansi.ForegroundColour | ansi.BackgroundColour,
        colour_type: str,
    ) -> str:
        """Creates the string name for the ANSI colour.

        Args:
            colour:
                The ANSI colour to convert.
            colour_type:
                The type of colour to suffix its name.

        Returns:
            The string name of the ANSI colour option.
        """
        name = colour.name.lower()

        if name == "reset":
            return f"{reset_symbol}{colour_type}"

        return f"{name}.{colour_type}"

    return {make_style_name(style): style for style in ansi.Style} | {
        make_colour_name(style, colour_type): style
        for styles, colour_types in [
            (ansi.ForegroundColour, ("foreground", "fg")),
            (ansi.BackgroundColour, ("background", "bg")),
        ]
        for style in styles
        for colour_type in colour_types
    }


class ANSIFormatter(logging.Formatter):
    """A logging formatter with ANSI escape sequence styling.

    Allows configuring log output colours and text styles using custom style tags in your format strings.

    To style your logs:
        - Wrap your desired options inside angle brackets `<...>`.
        - Multiple style options can be combined using a pipe separator (`|`), such as `<red.fg | bold | underline>`.
        - Specify foreground colours using `<color_name.fg>` or `<color_name.foreground>`. For example, `<red.fg>`.
        - Foreground colour can be reset with `</fg>` or `</foreground>`.
        - Specify background colours using `<color_name.bg>` or `<color_name.background>`. For example `<yellow.bg>`.
        - Background colour can be reset with `<bg>` or `</background>`.
        - Text styles such as `bold`, `faint`, `italic`, `underline` and `strikethrough` are supported and specified
          like `<bold>` or `<strikethrough>`.
        - Individual text styles can be reset by prepending a slash (`/`) to its name, such as `</bold>` and
          `</strikethrough`>.
        - For logging level dependent styling, use the `<level>` tag, which applies the log level's style according to
          the logging_level_to_style mapping.

    Attributes:
        RESET_SYMBOL:
            The symbol to reset styling in the template.
        OPTIONS_SEPARATOR:
            The symbol to separate options in the template.
        PATTERN:
            The regex to extract the ANSI sequence options from the template.
        LEVEL_VARIABLE:
            The template variable to start the level dependent styling.
        LOG_RECORD_LEVEL_VARIABLE:
            The variable to substitute for downstream formatting of log level styling.
        ANSI_OPTION_TO_ENUM:
            Mapping from the template ANSI option to its respective enum value.
        TEMPLATE_STYLE_ENDS:
            The template ends to use for a given style.
        logging_level_to_style:
            The mapping from logging level name to its ANSI escape sequence.
        template_start:
            The start string to use for the template variables.
        template_end:
            The end string to use for the template variables.
    """

    RESET_SYMBOL: ClassVar[str] = "/"
    OPTIONS_SEPARATOR: ClassVar[str] = "|"
    PATTERN: ClassVar[re.Pattern] = re.compile(
        rf"""
            <(?P<options>
                (?:
                    \s*
                    {re.escape(RESET_SYMBOL)}?
                    [a-z]+
                    \.?
                    [a-z]+
                    \s*
                    {re.escape(OPTIONS_SEPARATOR)}?
                )+
            )
            (?<!{re.escape(OPTIONS_SEPARATOR)})
            >
        """,
        flags=re.IGNORECASE | re.VERBOSE,
    )
    LEVEL_VARIABLE: ClassVar[str] = "level"
    LOG_RECORD_LEVEL_VARIABLE: ClassVar[str] = "level_style"
    ANSI_OPTION_TO_ENUM: ClassVar[dict[str, ansi.BackgroundColour | ansi.ForegroundColour | ansi.Style]] = (
        _make_ansi_option_to_enum(RESET_SYMBOL)
    )
    TEMPLATE_STYLE_ENDS: ClassVar[dict[str, tuple[str, str]]] = {
        "{": ("{", "}"),
        "%": ("%(", ")s"),
        "$": ("$", ""),
    }

    logging_level_to_style: dict[str, str]

    def __init__(
        self,
        *args: object | None,
        fmt: str | None = None,
        style: Literal["%", "{", "$"] = "%",
        enable_styling: bool = True,
        logging_level_to_style: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialised the ANSI escape sequence logging formatter.

        Args:
            *args:
                The additional positional arguments to pass to the base formatter.
            fmt:
                The logging format template.
            style:
                The style of variables in the logging format template.
            enable_styling:
                If true, styling is inserted in place of ANSI variables in the template. Otherwise, the ANSI variables
                are removed from the template.
            logging_level_to_style:
                The mapping from logging level name to its ANSI escape sequence. If a logging level is not provided,
                then no styling options will be applied in level dependent variables for that level.
            **kwargs:
                The additional keyword arguments to pass to the base formatter.
        """
        if style not in self.TEMPLATE_STYLE_ENDS:
            error_message = f"Invalid style {style!r}. Choose from: {', '.join(self.TEMPLATE_STYLE_ENDS)}."
            raise ValueError(error_message)

        self.template_start, self.template_end = self.TEMPLATE_STYLE_ENDS[style]

        if fmt:
            fmt = self._apply_static_styles(fmt, enable_styling=enable_styling)

        super().__init__(*args, fmt=fmt, style=style, **kwargs)

        logging_level_to_style = {level.upper(): options for level, options in (logging_level_to_style or {}).items()}
        logging_levels = {
            # Logging does not provide a public interface to extract a sequence of the true logging level names.
            # Traverse from the logging level numbers back to its true level name.
            logging.getLevelName(level_num)
            for level_num in logging.getLevelNamesMapping().values()
            # NOTSET will not be a log record level. It is only used for logging components with unset levels.
            if level_num != logging.NOTSET
        }
        self.logging_level_to_style = {}
        for level in logging_levels:
            if level not in logging_level_to_style:
                logger.debug("No configuration set for %s. No style changes will be applied.", level)
                self.logging_level_to_style[level] = ""
                continue

            options = logging_level_to_style[level]
            self.logging_level_to_style[level] = self.convert_style_options(options)

        extra_levels = logging_level_to_style.keys() - logging_levels
        if extra_levels:
            error_message = "ANSI formatter received unknown level configs."
            raise ExceptionGroup(
                error_message,
                [ValueError(f"{level!r} is an unknown level.") for level in extra_levels],
            )

    @classmethod
    def convert_style_options(cls, options: str) -> str:
        """Converts the style options into an ANSI escape sequence.

        Args:
            options:
                The options to process for the ANSI sequence.

        Returns:
            The respective ANSI escape sequence with the options stably concatenated.

        Raises:
            ExceptionGroup[ValueError]:
                An option did not map to a valid ANSI style.
                The level variable was being combined with other ANSI styles.
        """
        styles = []
        errors = []

        for option in options.split(cls.OPTIONS_SEPARATOR):
            option_ = option.strip().lower()
            if option_ == cls.LEVEL_VARIABLE:
                error_message = (
                    f"Level variable {option.strip()!r} must be standalone and cannot be joined with other options."
                )
                exception = ValueError(error_message)
                errors.append(exception)

            try:
                style = cls.ANSI_OPTION_TO_ENUM[option_]
            except KeyError as e:
                error_message = f"Invalid ANSI style option: {option_}."
                exception = ValueError(error_message)
                exception.__cause__ = e
                errors.append(exception)
                continue

            styles.append(style)

        if errors:
            error_message = f"Failed to generate ANSI escape sequence for option: {options}."
            raise ExceptionGroup(error_message, errors)

        return ansi.make_sequence(*styles)

    def _apply_static_styles(self, fmt: str, *, enable_styling: bool) -> str:
        """Applies the static styles to a format template.

        Static styles include all ANSI style variables that is not dependent on the logging level.

        Args:
            fmt:
                The template to format.
            enable_styling:
                If true, enable styling, otherwise no styling is inserted.

        Returns:
            The formatted template with the ANSI sequence options replaced, if styling is enabled, or stripped, if
            styling is disabled.
        """

        def replace(match: re.Match) -> str:
            """Replaces the ANSI variable match.

            Args:
                match:
                    The regex match.

            Returns:
                If styling is disabled, an empty string is returned.
                If the option is the logging level styling, the parsed template variable is injected.
                Otherwise, the style options are converted to an ANSI escape sequence.
            """
            if not enable_styling:
                return ""

            options = match.group("options")
            if options.strip().lower() == self.LEVEL_VARIABLE:
                return f"{self.template_start}{self.LOG_RECORD_LEVEL_VARIABLE}{self.template_end}"

            return self.convert_style_options(options)

        return self.PATTERN.sub(replace, fmt)

    def format(self, record: logging.LogRecord) -> str:
        """Formats the logging record into its string output.

        If colouring is enabled and the log record does not already contain a level style, then the styling for the log
        is applied.

        Args:
            record:
                The record to format into a log.

        Returns:
            The formatted log.
        """
        level_variable_name = self.LOG_RECORD_LEVEL_VARIABLE
        if not hasattr(record, level_variable_name):
            setattr(record, level_variable_name, self.logging_level_to_style[record.levelname])
        elif not ansi.is_valid_style_sequence(level_style := getattr(record, level_variable_name)):
            error_message = f"level_style must be an ANSI escape sequence for styling. Got: {level_style!r}."
            raise ValueError(error_message)

        return super().format(record)
