"""A resolver backed by an in-process table of subjects.

For development, tests, and single-tenant deployments where the caller list
is short and known. A real deployment replaces this with one that verifies an
SSO token or an assumed-role identity — the interface is the same and nothing
downstream changes.

It is honest about what it is: the "credential" is a shared secret compared
in constant time, not a signed token. That is adequate for a local demo and
nowhere near adequate for anything else, which the class docstring says
plainly so nobody discovers it in production.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hmac import compare_digest

from ..authz import HUMAN, Principal
from .base import GroupHierarchy, IdentityError, IdentityResolver


@dataclass(frozen=True)
class Subject:
    """One known caller, as configured.

    ``groups`` are as written — unexpanded. Expansion happens during
    ``resolve`` so the hierarchy stays in one place and a configuration file
    never has to repeat a group's ancestors.
    """

    subject_id: str
    groups: frozenset[str] = field(default_factory=frozenset)
    clearance: int | None = None
    kind: str = HUMAN


class StaticIdentityResolver(IdentityResolver):
    """Resolves callers from a fixed token-to-subject table.

    **Not suitable for production.** Tokens here are shared secrets held in
    memory, not signed credentials — there is no expiry, no revocation, and
    no issuer to check. Use it to run the system locally; replace it with a
    resolver that verifies a real token before anyone else can reach it.
    """

    def __init__(
        self,
        subjects: Mapping[str, Subject],
        hierarchy: GroupHierarchy | None = None,
    ) -> None:
        self._subjects = dict(subjects)
        self._hierarchy = hierarchy or GroupHierarchy()

    def resolve(self, credential: str) -> Principal:
        subject = self._lookup(credential)
        if subject is None:
            # One message for both "unknown token" and "no such subject".
            # Which it was belongs in a log, not in a reply to whoever is
            # trying tokens.
            raise IdentityError("credential could not be verified")

        return Principal.build(
            subject_id=subject.subject_id,
            groups=self._hierarchy.expand(subject.groups),
            clearance=subject.clearance,
            kind=subject.kind,
        )

    def _lookup(self, credential: str) -> Subject | None:
        """Compare against every token, in constant time.

        A plain dict lookup would be faster and would leak timing. Comparing
        against all of them keeps the work independent of how close a guess
        was — which matters little for a table of five and is the right habit
        for the code someone copies when writing the real resolver.
        """
        found: Subject | None = None
        for token, subject in self._subjects.items():
            if compare_digest(token, credential):
                found = subject
        return found
