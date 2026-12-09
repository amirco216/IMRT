"""
Logging setup for the project.

Usage in any module:

    from logger_config import get_logger
    logger = get_logger(__name__)

    logger.preprocess("...")   # also: logger.model, logger.solver, logger.test,
    logger.info("...")         # and the standard info / warning / error

Usage in an entry-point script (solver.py, json_check.py, ...), once at startup:

    from logger_config import configure_logging, add_file_logger
    configure_logging()                 # console output
    add_file_logger(results_folder)     # optional: also write run_process.log

The custom levels are registered when this module is imported, so modules can
log as soon as they import it; configure_logging() only decides where the
output goes and in what format.
"""
import logging
import os
import sys

# Custom levels sit between INFO (20) and WARNING (30), so they show at the default INFO level.
TEST = 25
PREPROCESS = 26
MODEL = 27
SOLVER = 28

_CUSTOM_LEVELS = {"TEST": TEST, "PREPROCESS": PREPROCESS, "MODEL": MODEL, "SOLVER": SOLVER}

# ANSI colors used on the console only
_COLORS = {
    "PREPROCESS": "\033[96m",  # cyan
    "MODEL": "\033[95m",       # purple
    "SOLVER": "\033[93m",      # yellow
    "TEST": "\033[92m",        # green
    "GUROBI": "\033[94m",      # blue
    "WARNING": "\033[33m",     # orange/dark yellow
    "ERROR": "\033[91m",       # red
    "CRITICAL": "\033[91m",
}
_RESET = "\033[0m"

_CONSOLE_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"
_FILE_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_FILE_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _register_custom_levels():
    """Add the level names and the logger.<level>() methods (e.g. logger.model)."""
    for name, level in _CUSTOM_LEVELS.items():
        logging.addLevelName(level, name)

        def log_at_level(self, message, *args, _level=level, **kwargs):
            if self.isEnabledFor(_level):
                self._log(_level, message, args, **kwargs)

        setattr(logging.Logger, name.lower(), log_at_level)


_register_custom_levels()


def get_logger(name: str) -> logging.Logger:
    """Return a logger that has the custom methods (preprocess, model, solver, test)."""
    return logging.getLogger(name)


class LabelFormatter(logging.Formatter):
    """Shows Gurobi's INFO messages (logger "gurobipy") as [GUROBI] instead of [INFO],
    so they are easy to tell apart from the project's own messages."""

    def _label(self, record) -> str:
        if record.name.startswith("gurobipy") and record.levelno == logging.INFO:
            return "GUROBI"
        return record.levelname

    def format(self, record):
        label = self._label(record)
        if label != record.levelname:
            # Work on a copy: the same record is passed to every handler
            record = logging.makeLogRecord(record.__dict__)
            record.levelname = label
        return super().format(record)


class ColorFormatter(LabelFormatter):
    """LabelFormatter plus a color per level, for the console."""

    def format(self, record):
        label = self._label(record)
        color = _COLORS.get(label)
        if color or label != record.levelname:
            record = logging.makeLogRecord(record.__dict__)
            record.levelname = f"{color}{label}{_RESET}" if color else label
        # Skip LabelFormatter.format: the label is already applied
        return logging.Formatter.format(self, record)


# Handlers we installed, so calling the setup twice replaces them instead of duplicating output
_console_handler = None
_file_handler = None


def configure_logging(level: int = logging.INFO, color: bool | None = None):
    """
    Send log messages to the console. Safe to call more than once.

    level: lowest level shown (logging.INFO shows everything, SOLVER shows only
           solver messages and warnings/errors, logging.WARNING only problems).
    color: True/False to force colors on/off; by default colors are used only
           when writing to a terminal (not when output is redirected to a file).
    """
    global _console_handler
    root = logging.getLogger()
    root.setLevel(level)

    if _console_handler is not None:
        root.removeHandler(_console_handler)

    if color is None:
        color = sys.stderr.isatty()
    formatter_cls = ColorFormatter if color else LabelFormatter

    _console_handler = logging.StreamHandler()
    _console_handler.setFormatter(formatter_cls(_CONSOLE_FORMAT, datefmt=_CONSOLE_DATEFMT))
    root.addHandler(_console_handler)


def add_file_logger(folder_path: str, filename: str = "run_process.log") -> str:
    """
    Also write every log message (including Gurobi's) to <folder_path>/<filename>,
    without colors. Calling it again switches to the new file. Returns the file path.
    """
    global _file_handler
    root = logging.getLogger()

    os.makedirs(folder_path, exist_ok=True)
    log_file_path = os.path.join(folder_path, filename)

    if _file_handler is not None:
        root.removeHandler(_file_handler)
        _file_handler.close()

    _file_handler = logging.FileHandler(log_file_path, mode="w")
    _file_handler.setFormatter(LabelFormatter(_FILE_FORMAT, datefmt=_FILE_DATEFMT))
    root.addHandler(_file_handler)
    return log_file_path
