import logging
def configure_logging():
    # Define custom TEST level
    TEST_LEVEL = 25
    PREPROCESS_LEVEL = 26
    MODEL_LEVEL = 27
    SOLVER_LEVEL = 28
    logging.addLevelName(TEST_LEVEL, "TEST")
    logging.addLevelName(PREPROCESS_LEVEL, "PREPROCESS")
    logging.addLevelName(MODEL_LEVEL, "MODEL")
    logging.addLevelName(SOLVER_LEVEL, "SOLVER")

    def preprocess(self, message, *args, **kwargs):
        if self.isEnabledFor(PREPROCESS_LEVEL):
            self._log(PREPROCESS_LEVEL, message, args, **kwargs)

    def model(self, message, *args, **kwargs):
        if self.isEnabledFor(MODEL_LEVEL):
            self._log(MODEL_LEVEL, message, args, **kwargs)

    def solver(self, message, *args, **kwargs):
        if self.isEnabledFor(SOLVER_LEVEL):
            self._log(SOLVER_LEVEL, message, args, **kwargs)

    def test(self, message, *args, **kwargs):
        if self.isEnabledFor(TEST_LEVEL):
            self._log(TEST_LEVEL, message, args, **kwargs)

    logging.Logger.test = test
    logging.Logger.preprocess = preprocess
    logging.Logger.model = model
    logging.Logger.solver = solver
    # ANSI color codes
    CYAN = "\033[96m"
    PURPLE = "\033[95m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            levelname = record.levelname
            if levelname == "PREPROCESS":
                record.levelname = f"{CYAN}{levelname}{RESET}"
            elif levelname == "MODEL":
                record.levelname = f"{PURPLE}{levelname}{RESET}"
            elif levelname == "SOLVER":
                record.levelname = f"{YELLOW}{levelname}{RESET}"
            elif levelname == "TEST":
                record.levelname = f"{GREEN}{levelname}{RESET}"
            elif levelname == "INFO":
                record.levelname = f"{RESET}{levelname}{RESET}"
            return super().format(record)

    formatter = CustomFormatter("[%(levelname)s] %(message)s")

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler]
    )


def add_file_logger(folder_path: str):
    """
    Adds a file handler to save all console logs to a text file in the results folder.
    """
    import os
    import logging

    # Ensure the directory exists
    os.makedirs(folder_path, exist_ok=True)

    # Define the log file path
    log_file_path = os.path.join(folder_path, "run_process.log")

    # Create a standard text formatter
    file_formatter = logging.Formatter("[%(levelname)s] %(message)s")

    # Create the file handler
    file_handler = logging.FileHandler(log_file_path, mode='w')
    file_handler.setFormatter(file_formatter)

    # Attach it to the root logger
    logging.getLogger().addHandler(file_handler)
