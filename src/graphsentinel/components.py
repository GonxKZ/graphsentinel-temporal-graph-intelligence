"""Finds components by the name of their module, so that adding one never touches a shared file."""

import importlib
import pkgutil
from dataclasses import dataclass
from typing import cast

from graphsentinel.contracts.datasets import AnyDatasetSpec, DatasetSpec
from graphsentinel.contracts.detectors import AnyDetectorSpec, DetectorSpec
from graphsentinel.errors import UserError


class UnknownComponentError(UserError, LookupError):
    """The name does not match any module of the family."""


@dataclass(frozen=True, slots=True)
class Family[T]:
    """Modules of `package` that export a `kind` under the name `attribute`."""

    package: str
    attribute: str
    kind: type

    def names(self) -> tuple[str, ...]:
        """List the modules without importing them: some of them need PyTorch."""
        paths = importlib.import_module(self.package).__path__
        found = (module.name for module in pkgutil.iter_modules(paths))
        return tuple(sorted(name for name in found if not name.startswith("_")))

    def load(self, name: str) -> T:
        if name not in self.names():
            raise UnknownComponentError(f"{self.package} has no {name!r}; it has {', '.join(self.names())}")
        component = getattr(importlib.import_module(f"{self.package}.{name}"), self.attribute, None)
        if not isinstance(component, self.kind):
            raise TypeError(f"{self.package}.{name}.{self.attribute} is not a {self.kind.__name__}")
        return cast("T", component)


DATASETS = Family[AnyDatasetSpec]("graphsentinel.data.sources", "SOURCE", DatasetSpec)
DETECTORS = Family[AnyDetectorSpec]("graphsentinel.detectors", "SPEC", DetectorSpec)
