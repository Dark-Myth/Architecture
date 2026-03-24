class PlatformError(Exception):
    """Base exception for platform-level failures."""


class RegistryError(PlatformError):
    """Raised when registry operations fail."""


class ConfigError(PlatformError):
    """Raised when configuration is invalid or inconsistent."""


class ContractMismatchError(PlatformError):
    """Raised when component contracts are incompatible."""


class WorkflowExecutionError(PlatformError):
    """Raised when workflow node execution fails."""
