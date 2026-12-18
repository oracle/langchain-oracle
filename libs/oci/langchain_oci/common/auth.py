# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Shared OCI authentication utilities."""

import os
from enum import Enum
from typing import Any, Dict, Optional, Tuple, Union

# Default timeout: (connect_timeout, read_timeout) in seconds.
# Overrides the OCI SDK default of (10, 60) because long-context LLM generation
# and streaming calls routinely exceed 60s read timeout. Connect timeout kept at
# the SDK default. Override via OCI_REQUEST_TIMEOUT env var (read timeout only)
# or pass timeout= to create_oci_client_kwargs.
_DEFAULT_CONNECT_TIMEOUT = 10
_DEFAULT_READ_TIMEOUT = 240


class OCIAuthType(Enum):
    """OCI authentication types as enumerator."""

    API_KEY = 1
    SECURITY_TOKEN = 2
    INSTANCE_PRINCIPAL = 3
    RESOURCE_PRINCIPAL = 4


Seconds = Union[int, float]
"""A timeout in seconds; fractions are kept (``0.5`` is half a second)."""

TimeoutSpec = Union[Seconds, Tuple[Seconds, Seconds]]
"""A read timeout, or a ``(connect_timeout, read_timeout)`` pair."""


def _check_timeout_seconds(value: Any, what: str) -> Seconds:
    """Return ``value`` when it is a positive number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{what} must be a number of seconds, got {value!r}. Use a read "
            "timeout such as 30 or 0.5, or a (connect, read) tuple."
        )
    if value <= 0:
        raise ValueError(f"{what} must be greater than 0 seconds, got {value!r}.")
    return value


def _resolve_timeout(
    timeout: Optional[TimeoutSpec] = None,
) -> Tuple[Seconds, Seconds]:
    """Resolve timeout from parameter or OCI_REQUEST_TIMEOUT env var.

    Fractional seconds are preserved: ``0.5`` becomes ``(10, 0.5)``.
    """
    if timeout is not None:
        if isinstance(timeout, tuple):
            if len(timeout) != 2:
                raise ValueError(
                    "timeout tuple must be (connect_timeout, read_timeout), "
                    f"got {timeout!r}."
                )
            return (
                _check_timeout_seconds(timeout[0], "connect timeout"),
                _check_timeout_seconds(timeout[1], "read timeout"),
            )
        return (_DEFAULT_CONNECT_TIMEOUT, _check_timeout_seconds(timeout, "timeout"))

    env_timeout = os.environ.get("OCI_REQUEST_TIMEOUT")
    if env_timeout:
        try:
            read_timeout = float(env_timeout)
        except ValueError:
            raise ValueError(
                f"OCI_REQUEST_TIMEOUT must be a number of seconds, got {env_timeout!r}."
            ) from None
        if read_timeout.is_integer():
            read_timeout = int(read_timeout)
        return (
            _DEFAULT_CONNECT_TIMEOUT,
            _check_timeout_seconds(read_timeout, "OCI_REQUEST_TIMEOUT"),
        )

    return (_DEFAULT_CONNECT_TIMEOUT, _DEFAULT_READ_TIMEOUT)


def _resolve_retry_strategy(max_retries: Optional[int] = None) -> Any:
    """Build the OCI SDK retry strategy for a ``max_retries`` setting.

    ``None`` keeps the SDK default (up to 8 attempts). ``0`` disables retries.
    Any other value allows that many retries after the first attempt, with the
    same retryable errors and time limit as the SDK default.
    """
    import oci

    if max_retries is None:
        return oci.retry.DEFAULT_RETRY_STRATEGY
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise ValueError("max_retries must be an integer")
    if max_retries < 0:
        raise ValueError("max_retries must be greater than or equal to 0")
    if max_retries == 0:
        return oci.retry.NoneRetryStrategy()
    return (
        oci.retry.RetryStrategyBuilder()
        .add_max_attempts(max_attempts=max_retries + 1)
        .add_total_elapsed_time(total_elapsed_time_seconds=600)
        .add_service_error_check(
            service_error_retry_config=(
                oci.retry.retry_checkers.RETRYABLE_STATUSES_AND_CODES
            ),
            service_error_retry_on_any_5xx=True,
        )
        .get_retry_strategy()
    )


def create_oci_client_kwargs(
    auth_type: str,
    service_endpoint: Optional[str] = None,
    auth_file_location: str = "~/.oci/config",
    auth_profile: str = "DEFAULT",
    timeout: Optional[TimeoutSpec] = None,
    max_retries: Optional[int] = None,
) -> Dict[str, Any]:
    """Create OCI client kwargs based on authentication type.

    This function consolidates the authentication logic that was duplicated
    across multiple modules (llms, embeddings, chat_models).

    Args:
        auth_type: The authentication type (API_KEY, SECURITY_TOKEN,
                   INSTANCE_PRINCIPAL, or RESOURCE_PRINCIPAL).
        service_endpoint: The OCI service endpoint URL.
        auth_file_location: Path to the OCI config file.
        auth_profile: The profile name in the OCI config file.
        timeout: Request timeout. Can be an int/float (read timeout in seconds),
                 or a tuple of (connect_timeout, read_timeout). Defaults to
                 (10, 240). Override globally via OCI_REQUEST_TIMEOUT env var.
        max_retries: Maximum number of retries after the first attempt. ``None``
                 keeps the OCI SDK default retry strategy; ``0`` disables retries.

    Returns:
        Dict with 'config' and/or 'signer' keys ready for OCI client initialization.

    Raises:
        ImportError: If the oci package is not installed.
        ValueError: If an invalid auth_type is provided.
    """
    try:
        import oci
    except ImportError as ex:
        raise ImportError(
            "Could not import oci python package. "
            "Please make sure you have the oci package installed."
        ) from ex

    client_kwargs: Dict[str, Any] = {
        "config": {},
        "signer": None,
        "service_endpoint": service_endpoint,
        "retry_strategy": _resolve_retry_strategy(max_retries),
        "timeout": _resolve_timeout(timeout),
    }

    if auth_type == OCIAuthType.API_KEY.name:
        client_kwargs["config"] = oci.config.from_file(
            file_location=auth_file_location,
            profile_name=auth_profile,
        )
        client_kwargs.pop("signer", None)
    elif auth_type == OCIAuthType.SECURITY_TOKEN.name:

        def make_security_token_signer(oci_config: Dict[str, Any]) -> Any:
            key_file = oci_config["key_file"]
            security_token_file = oci_config["security_token_file"]
            pk = oci.signer.load_private_key_from_file(key_file, None)
            with open(security_token_file, encoding="utf-8") as f:
                st_string = f.read()
            return oci.auth.signers.SecurityTokenSigner(st_string, pk)

        client_kwargs["config"] = oci.config.from_file(
            file_location=auth_file_location,
            profile_name=auth_profile,
        )
        client_kwargs["signer"] = make_security_token_signer(
            oci_config=client_kwargs["config"]
        )
    elif auth_type == OCIAuthType.INSTANCE_PRINCIPAL.name:
        client_kwargs["signer"] = (
            oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
        )
    elif auth_type == OCIAuthType.RESOURCE_PRINCIPAL.name:
        client_kwargs["signer"] = oci.auth.signers.get_resource_principals_signer()
    else:
        raise ValueError(
            f"Please provide valid value to auth_type, '{auth_type}' is not valid. "
            f"Valid values are: {[e.name for e in OCIAuthType]}"
        )

    return client_kwargs
