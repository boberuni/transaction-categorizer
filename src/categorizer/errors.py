"""Errors we expect and explain to the user (the CLI prints them without a traceback)."""


class CategorizerError(Exception):
    """Base class: anything the user can fix (bad file, missing key, API down)."""


class InputError(CategorizerError):
    """The CSV can't be used: missing, empty, wrong columns or unreadable amounts."""


class MissingApiKeyError(CategorizerError):
    """We need to call the API but there is no key."""


class ApiFailedError(CategorizerError):
    """The API kept failing (after retries) or rejected the request."""
