"""Keep local revision checks independent of Git's parent process and credentials."""

import os


def git_environment():
    """Only used for local reads. Leave the user's shell and network setup intact."""
    redirected = {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in redirected
        and not name.upper().startswith("GIT_CONFIG_")
        and not name.upper().endswith("_API_KEY")
    }
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env
