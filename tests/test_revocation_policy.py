# Copyright (c) The pyOpenSSL developers
# See LICENSE for details.

"""
Tests for :class:`OpenSSL.crypto.RevocationPolicy` and its integration with
:class:`OpenSSL.crypto.X509StoreContext` and
:class:`OpenSSL.SSL.Connection`.

The offline usage reuses the CRL fixtures in :mod:`tests.test_crypto`
(``TestCRL._make_test_crl_cryptography`` and the checked-in PEM chain), while
the TLS usage reuses the certificate chain and memory-BIO handshake helpers
in :mod:`tests.test_ssl` (``_create_certificate_chain``,
``handshake_in_memory`` and ``interact_in_memory``).
"""

from __future__ import annotations

import datetime
import typing

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.extensions import CRLReason, ReasonFlags

from OpenSSL.crypto import (
    FILETYPE_PEM,
    X509,
    PKey,
    RevocationPolicy,
    X509Store,
    X509StoreContext,
    X509StoreContextError,
    load_certificate,
    load_privatekey,
)
from OpenSSL.SSL import (
    VERIFY_PEER,
    Connection,
    Context,
    Session,
    SSLv23_METHOD,
    WantReadError,
)
from OpenSSL.SSL import (
    Error as SSLError,
)
from tests.test_crypto import (
    TestCRL,
    intermediate_cert_pem,
    intermediate_key_pem,
    intermediate_server_cert_pem,
    root_cert_pem,
    root_key_pem,
)
from tests.test_ssl import (
    _create_certificate_chain,
    get_ssl_error_reason,
    handshake,
    handshake_in_memory,
    interact_in_memory,
    socket_pair,
)

UTC = datetime.timezone.utc
# The repository CRL fixture uses thisUpdate 2014-06-01 and
# nextUpdate year 5000, so any time after 2014 works as ``at``.
AT = datetime.datetime(2015, 6, 1, 0, 0, 0, tzinfo=UTC)

root_cert = load_certificate(FILETYPE_PEM, root_cert_pem)
root_key = load_privatekey(FILETYPE_PEM, root_key_pem)
intermediate_cert = load_certificate(FILETYPE_PEM, intermediate_cert_pem)
intermediate_key = load_privatekey(FILETYPE_PEM, intermediate_key_pem)
server_cert = load_certificate(FILETYPE_PEM, intermediate_server_cert_pem)


def make_crl(
    issuer: X509,
    issuer_key: PKey,
    *,
    revoked: typing.Sequence[X509] = (),
    this_update: datetime.datetime = datetime.datetime(2014, 6, 1),
    next_update: datetime.datetime = datetime.datetime(5000, 6, 1),
    revocation_date: datetime.datetime = datetime.datetime(2014, 6, 1),
    signing_key: PKey | None = None,
) -> x509.CertificateRevocationList:
    """
    Build a complete, directly-signed CRL with ``cryptography``, mirroring
    :meth:`TestCRL._make_test_crl_cryptography` but with controllable times
    and revoked certificates.
    """
    builder = x509.CertificateRevocationListBuilder()
    builder = builder.issuer_name(issuer.to_cryptography().subject)
    for cert in revoked:
        revoked_certificate = (
            x509.RevokedCertificateBuilder()
            .serial_number(cert.get_serial_number())
            .revocation_date(revocation_date)
            .add_extension(CRLReason(ReasonFlags.unspecified), False)
            .build()
        )
        builder = builder.add_revoked_certificate(revoked_certificate)

    builder = builder.last_update(this_update)
    builder = builder.next_update(next_update)

    key = (signing_key or issuer_key).to_cryptography_key()
    assert isinstance(key, rsa.RSAPrivateKey)
    return builder.sign(key, algorithm=hashes.SHA512())


def build_memory_tls_chain() -> tuple[
    tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]
]:
    return typing.cast(
        "tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]]",
        _create_certificate_chain(),
    )


class TestRevocationPolicyConstruction:
    """
    Validation and fixed-input behavior of :class:`RevocationPolicy`.
    """

    def test_empty_crls(self) -> None:
        policy = RevocationPolicy([], at=AT)
        assert policy.at == AT

    def test_naive_at_is_utc(self) -> None:
        policy = RevocationPolicy(
            [], at=datetime.datetime(2020, 1, 1, 12, 0, 0)
        )
        assert policy.at == datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)

    @pytest.mark.parametrize(
        "at",
        [
            datetime.date(2020, 1, 1),
            "2020-01-01T00:00:00Z",
            None,
            1577836800,
        ],
    )
    def test_invalid_at(self, at: typing.Any) -> None:
        with pytest.raises(ValueError):
            RevocationPolicy([], at=at)

    @pytest.mark.parametrize("crls", [None, "crls", 123, {"a": 1}, b"crls"])
    def test_invalid_crls_container(self, crls: typing.Any) -> None:
        with pytest.raises(ValueError):
            RevocationPolicy(crls, at=AT)

    @pytest.mark.parametrize(
        "pair",
        [
            (root_cert,),
            (root_cert, make_crl(root_cert, root_key), root_cert),
            [root_cert],
        ],
    )
    def test_invalid_pair_arity(self, pair: typing.Any) -> None:
        with pytest.raises(ValueError):
            RevocationPolicy([pair], at=AT)

    def test_invalid_pair_element_types(self) -> None:
        crl = make_crl(root_cert, root_key)
        with pytest.raises(ValueError):
            RevocationPolicy([("not-a-cert", crl)], at=AT)  # type: ignore[list-item]
        with pytest.raises(ValueError):
            RevocationPolicy([(root_cert, object())], at=AT)  # type: ignore[list-item]
        with pytest.raises(ValueError):
            RevocationPolicy([(object(), crl)], at=AT)  # type: ignore[list-item]

    def test_issuer_name_mismatch(self) -> None:
        # A CRL issued by the intermediate but paired with the root.
        crl = make_crl(intermediate_cert, intermediate_key)
        with pytest.raises(ValueError, match="issuer name"):
            RevocationPolicy([(root_cert, crl)], at=AT)

    def test_signature_mismatch(self) -> None:
        # Same issuer name as the root, but signed by an unrelated key.
        other_key = PKey.from_cryptography_key(
            rsa.generate_private_key(public_exponent=65537, key_size=2048)
        )
        crl = make_crl(root_cert, other_key)
        with pytest.raises(ValueError, match="signature"):
            RevocationPolicy([(root_cert, crl)], at=AT)

    def test_duplicate_slot_conflicting_der_rejected(self) -> None:
        empty_crl = make_crl(root_cert, root_key)
        revoked_crl = make_crl(
            root_cert, root_key, revoked=[intermediate_cert]
        )
        with pytest.raises(ValueError, match="identical DER"):
            RevocationPolicy(
                [(root_cert, empty_crl), (root_cert, revoked_crl)], at=AT
            )

    def test_duplicate_slot_identical_der_accepted(self) -> None:
        crl = make_crl(root_cert, root_key)
        policy = RevocationPolicy([(root_cert, crl), (root_cert, crl)], at=AT)
        # The duplicated CRL is accepted and the policy still applies.
        policy.check_chain([intermediate_cert, root_cert])

    def test_inputs_are_fixed_at_construction(self) -> None:
        crls: list[tuple[X509, x509.CertificateRevocationList]] = [
            (
                root_cert,
                make_crl(root_cert, root_key, revoked=[intermediate_cert]),
            )
        ]
        policy = RevocationPolicy(crls, at=AT)

        # Mutating the caller's list after construction must not change the
        # policy: the revoked intermediate is still rejected.
        crls.clear()
        with pytest.raises(X509StoreContextError) as exc_info:
            policy.check_chain([intermediate_cert, root_cert])
        assert exc_info.value.certificate is intermediate_cert


class TestRevocationPolicySelection:
    """
    The per-pair selection and rejection rules, exercised directly against
    adjacent ``(child, issuer)`` pairs.
    """

    def test_unconfigured_issuer_is_skipped(self) -> None:
        root_crl = make_crl(root_cert, root_key)
        policy = RevocationPolicy([(root_cert, root_crl)], at=AT)
        # The intermediate is the issuer of the server cert but has no CRL
        # configured: this pair is left unchecked ("没配置的照旧").
        policy.check_chain([server_cert, intermediate_cert])
        # The configured root pair has an empty CRL and passes.
        policy.check_chain([intermediate_cert, root_cert])

    def test_no_crl_eligible_before_at_rejects(self) -> None:
        crl = make_crl(
            root_cert, root_key, this_update=datetime.datetime(2020, 1, 1)
        )
        policy = RevocationPolicy(
            [(root_cert, crl)], at=datetime.datetime(2015, 1, 1, tzinfo=UTC)
        )
        with pytest.raises(X509StoreContextError) as exc_info:
            policy.check_chain([intermediate_cert, root_cert])
        error = exc_info.value
        assert str(error) == "unable to get certificate CRL"
        assert error.certificate is intermediate_cert
        assert error.errors[0] == 3  # X509_V_ERR_UNABLE_TO_GET_CRL
        assert error.errors[1] == 0

    def test_expired_crl_rejects(self) -> None:
        crl = make_crl(
            root_cert,
            root_key,
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2021, 1, 1),
        )
        policy = RevocationPolicy(
            [(root_cert, crl)], at=datetime.datetime(2025, 1, 1, tzinfo=UTC)
        )
        with pytest.raises(X509StoreContextError) as exc_info:
            policy.check_chain([intermediate_cert, root_cert])
        assert str(exc_info.value) == "CRL has expired"
        assert exc_info.value.errors[0] == 12  # X509_V_ERR_CRL_HAS_EXPIRED

    def test_newest_eligible_crl_is_selected(self) -> None:
        old_revoking = make_crl(
            intermediate_cert,
            intermediate_key,
            revoked=[server_cert],
            this_update=datetime.datetime(2010, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
            revocation_date=datetime.datetime(2010, 1, 1),
        )
        new_empty = make_crl(
            intermediate_cert,
            intermediate_key,
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
        )
        policy = RevocationPolicy(
            [
                (intermediate_cert, old_revoking),
                (intermediate_cert, new_empty),
            ],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )
        # The newest CRL (empty) is selected; the old revocation is ignored.
        policy.check_chain([server_cert, intermediate_cert])

    def test_newest_revoking_crl_rejects(self) -> None:
        old_empty = make_crl(
            intermediate_cert,
            intermediate_key,
            this_update=datetime.datetime(2010, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
        )
        new_revoking = make_crl(
            intermediate_cert,
            intermediate_key,
            revoked=[server_cert],
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
            revocation_date=datetime.datetime(2020, 1, 1),
        )
        policy = RevocationPolicy(
            [
                (intermediate_cert, old_empty),
                (intermediate_cert, new_revoking),
            ],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )
        with pytest.raises(X509StoreContextError) as exc_info:
            policy.check_chain([server_cert, intermediate_cert])
        assert str(exc_info.value) == "certificate revoked"
        assert exc_info.value.certificate is server_cert
        assert exc_info.value.errors[0] == 23  # X509_V_ERR_CERT_REVOKED
        assert exc_info.value.errors[1] == 0

    def test_at_before_newest_this_update_uses_old_crl(self) -> None:
        old_revoking = make_crl(
            intermediate_cert,
            intermediate_key,
            revoked=[server_cert],
            this_update=datetime.datetime(2010, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
            revocation_date=datetime.datetime(2010, 1, 1),
        )
        new_empty = make_crl(
            intermediate_cert,
            intermediate_key,
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
        )
        policy = RevocationPolicy(
            [
                (intermediate_cert, old_revoking),
                (intermediate_cert, new_empty),
            ],
            at=datetime.datetime(2015, 1, 1, tzinfo=UTC),
        )
        # The 2020 CRL is not yet eligible; the 2010 CRL is selected and
        # revokes the server certificate.
        with pytest.raises(X509StoreContextError):
            policy.check_chain([server_cert, intermediate_cert])

    def test_rejection_does_not_fall_back_to_older_crl(self) -> None:
        newest_expired_empty = make_crl(
            root_cert,
            root_key,
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2021, 1, 1),
        )
        older_valid_empty = make_crl(
            root_cert,
            root_key,
            this_update=datetime.datetime(2010, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
        )
        policy = RevocationPolicy(
            [
                (root_cert, newest_expired_empty),
                (root_cert, older_valid_empty),
            ],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )
        # The newest eligible CRL is expired at ``at``; the policy must reject
        # rather than silently selecting the older still-valid CRL.
        with pytest.raises(X509StoreContextError, match="CRL has expired"):
            policy.check_chain([intermediate_cert, root_cert])

    def test_revocation_after_at_does_not_reject(self) -> None:
        crl = make_crl(
            intermediate_cert,
            intermediate_key,
            revoked=[server_cert],
            this_update=datetime.datetime(2020, 1, 1),
            next_update=datetime.datetime(2030, 1, 1),
            revocation_date=datetime.datetime(2026, 1, 1),
        )
        policy = RevocationPolicy(
            [(intermediate_cert, crl)],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )
        # The revocation happened after ``at``, so at the evaluation time the
        # certificate was not yet revoked.
        policy.check_chain([server_cert, intermediate_cert])

    def test_revocation_at_exactly_at_rejects(self) -> None:
        at_exact = datetime.datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC)
        crl = make_crl(
            intermediate_cert,
            intermediate_key,
            revoked=[server_cert],
            revocation_date=datetime.datetime(2025, 6, 1, 0, 0, 0),
        )
        policy = RevocationPolicy([(intermediate_cert, crl)], at=at_exact)
        with pytest.raises(X509StoreContextError, match="certificate revoked"):
            policy.check_chain([server_cert, intermediate_cert])

    def test_chain_tail_is_not_checked(self) -> None:
        # Even a CRL that "revokes" the root/self-signed tail never rejects
        # for the tail pair, because the chain tail has no adjacent issuer.
        root_revoking_root = make_crl(root_cert, root_key, revoked=[root_cert])
        policy = RevocationPolicy([(root_cert, root_revoking_root)], at=AT)
        # A one-certificate chain has no adjacent pairs at all.
        policy.check_chain([root_cert])


class TestRevocationPolicyOfflineUsage:
    """
    Usage site 1: ``X509StoreContext(..., revocation=policy)`` with the
    repository's CRL fixtures.
    """

    def _store(self) -> X509Store:
        store = X509Store()
        store.add_cert(root_cert)
        return store

    def test_verify_and_chain_with_policy(self) -> None:
        root_crl = TestCRL._make_test_crl_cryptography(
            root_cert, root_key, certs=[]
        )
        intermediate_crl = TestCRL._make_test_crl_cryptography(
            intermediate_cert, intermediate_key, certs=[]
        )
        policy = RevocationPolicy(
            [(root_cert, root_crl), (intermediate_cert, intermediate_crl)],
            at=AT,
        )

        store_ctx = X509StoreContext(
            self._store(),
            server_cert,
            chain=[intermediate_cert],
            revocation=policy,
        )
        assert store_ctx.verify_certificate() is None  # type: ignore[func-returns-value]
        chain = store_ctx.get_verified_chain()
        assert [cert.get_subject().CN for cert in chain] == [
            "intermediate-service",
            "intermediate",
            "Testing Root CA",
        ]

    def test_revoked_intermediate_rejects_from_both_methods(self) -> None:
        root_crl = TestCRL._make_test_crl_cryptography(
            root_cert, root_key, certs=[intermediate_cert]
        )
        intermediate_crl = TestCRL._make_test_crl_cryptography(
            intermediate_cert, intermediate_key, certs=[]
        )
        policy = RevocationPolicy(
            [(root_cert, root_crl), (intermediate_cert, intermediate_crl)],
            at=AT,
        )

        store_ctx = X509StoreContext(
            self._store(),
            server_cert,
            chain=[intermediate_cert],
            revocation=policy,
        )
        with pytest.raises(X509StoreContextError) as verify_info:
            store_ctx.verify_certificate()
        assert str(verify_info.value) == "certificate revoked"
        assert verify_info.value.certificate.get_subject().CN == "intermediate"
        assert verify_info.value.errors[0] == 23
        assert verify_info.value.errors[1] == 1

        # A fresh verification through get_verified_chain rejects the same
        # fixed chain and policy; no alternate chain is consulted.
        with pytest.raises(X509StoreContextError) as chain_info:
            store_ctx.get_verified_chain()
        assert str(chain_info.value) == "certificate revoked"
        assert chain_info.value.certificate.get_subject().CN == "intermediate"

    def test_omitting_policy_preserves_old_behavior(self) -> None:
        # No OpenSSL CRL flags and no policy: the chain verifies even though a
        # policy built from the repository's revoking CRL would reject it.
        store_ctx = X509StoreContext(
            self._store(), server_cert, chain=[intermediate_cert]
        )
        assert store_ctx.verify_certificate() is None  # type: ignore[func-returns-value]
        chain = store_ctx.get_verified_chain()
        assert len(chain) == 3

    def test_empty_policy_offline_is_a_noop(self) -> None:
        # An empty CRL list is allowed and checks no pair, so verification
        # succeeds exactly as without a policy.
        policy = RevocationPolicy((), at=AT)
        store_ctx = X509StoreContext(
            self._store(),
            server_cert,
            chain=[intermediate_cert],
            revocation=policy,
        )
        assert store_ctx.verify_certificate() is None  # type: ignore[func-returns-value]
        assert len(store_ctx.get_verified_chain()) == 3

    def test_invalid_revocation_argument_type(self) -> None:
        with pytest.raises(TypeError):
            X509StoreContext(
                self._store(),
                server_cert,
                chain=[intermediate_cert],
                revocation=object(),  # type: ignore[arg-type]
            )


class TestRevocationPolicyTLSUsage:
    """
    Usage site 2: ``SSL.Connection(ctx, socket=None, revocation=policy)``
    driven with the repository's in-memory handshake fixtures.
    """

    @pytest.fixture
    def chain(
        self,
    ) -> tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]]:
        return build_memory_tls_chain()

    def _server_connection(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> Connection:
        (_server_key, server_certificate) = chain[2]
        (_intermediate_key, intermediate_certificate) = chain[1]
        server_context = Context(SSLv23_METHOD)
        server_context.use_privatekey(_server_key)
        server_context.use_certificate(server_certificate)
        server_context.add_extra_chain_cert(
            intermediate_certificate.to_cryptography()
        )
        return Connection(server_context, None)

    def _client_context(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> Context:
        (_root_key, root_certificate) = chain[0]
        client_context = Context(SSLv23_METHOD)
        cert_store = client_context.get_cert_store()
        assert cert_store is not None
        cert_store.add_cert(root_certificate)
        client_context.set_verify(VERIFY_PEER)
        return client_context

    def _healthy_policy(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> RevocationPolicy:
        (root_key, root_certificate) = chain[0]
        (intermediate_key, intermediate_certificate) = chain[1]
        root_crl = make_crl(root_certificate, root_key)
        intermediate_crl = make_crl(intermediate_certificate, intermediate_key)
        return RevocationPolicy(
            [
                (root_certificate, root_crl),
                (intermediate_certificate, intermediate_crl),
            ],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )

    def _revoking_policy(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> RevocationPolicy:
        (root_key, root_certificate) = chain[0]
        (_intermediate_key, intermediate_certificate) = chain[1]
        root_crl = make_crl(
            root_certificate, root_key, revoked=[intermediate_certificate]
        )
        return RevocationPolicy(
            [(root_certificate, root_crl)],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )

    def test_memory_handshake_and_data_with_policy(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        server = self._server_connection(chain)
        client = Connection(
            self._client_context(chain),
            None,
            revocation=self._healthy_policy(chain),
        )

        # The repository's in-memory handshake fixture drives both memory
        # BIOs to completion; the policy must be checked before success.
        handshake_in_memory(client, server)

        verified_chain = client.get_verified_chain()
        assert verified_chain is not None
        assert [cert.get_subject().CN for cert in verified_chain] == [
            "Server Certificate",
            "Intermediate Certificate",
            "Authority Certificate",
        ]
        assert client._revocation_checked is True

        # Application data delivered through the implicit read/write path
        # works after the policy has passed.
        client.send(b"usage-site-two")
        result = interact_in_memory(client, server)
        assert result is not None
        (_connection, data) = result
        assert data == b"usage-site-two"

    def test_waiting_for_handshake_still_reports_want_read(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        client = Connection(
            self._client_context(chain),
            None,
            revocation=self._healthy_policy(chain),
        )
        client.set_connect_state()
        with pytest.raises(WantReadError):
            client.do_handshake()
        assert client._revocation_checked is False

    def test_rejected_handshake_locks_connection(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        server = self._server_connection(chain)
        client = Connection(
            self._client_context(chain),
            None,
            revocation=self._revoking_policy(chain),
        )

        with pytest.raises(SSLError) as handshake_info:
            handshake_in_memory(client, server)
        assert (
            get_ssl_error_reason(handshake_info.value) == "certificate revoked"
        )

        # The rejection is sticky: every later handshake or read/write call
        # raises SSL.Error.
        with pytest.raises(SSLError):
            client.do_handshake()
        with pytest.raises(SSLError):
            client.recv(1024)
        with pytest.raises(SSLError):
            client.recv_into(bytearray(16))
        with pytest.raises(SSLError):
            client.send(b"after-rejection")
        with pytest.raises(SSLError):
            client.sendall(b"after-rejection")

        # Session resumption is incompatible with a per-connection policy.
        with pytest.raises(ValueError):
            client.set_session(Session())

    def test_set_session_rejected_even_before_handshake(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        client = Connection(
            self._client_context(chain),
            None,
            revocation=self._healthy_policy(chain),
        )
        with pytest.raises(ValueError):
            client.set_session(Session())

    def test_misuse_without_verify_peer(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        policy = self._healthy_policy(chain)
        context = Context(SSLv23_METHOD)  # default VERIFY_NONE
        with pytest.raises(ValueError, match="VERIFY_PEER"):
            Connection(context, None, revocation=policy)

    def test_misuse_with_custom_verify_callback(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        policy = self._healthy_policy(chain)
        context = Context(SSLv23_METHOD)
        context.set_verify(
            VERIFY_PEER, lambda conn, cert, errnum, depth, ok: True
        )
        with pytest.raises(ValueError, match="custom verification callback"):
            Connection(context, None, revocation=policy)

    def test_misuse_with_non_policy_object(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        with pytest.raises(ValueError, match="RevocationPolicy"):
            Connection(
                self._client_context(chain),
                None,
                revocation=object(),  # type: ignore[arg-type]
            )

    def test_empty_policy_behaves_like_omitted(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        server = self._server_connection(chain)
        client = Connection(
            self._client_context(chain),
            None,
            revocation=RevocationPolicy(
                [], at=datetime.datetime(2025, 1, 1, tzinfo=UTC)
            ),
        )
        handshake_in_memory(client, server)
        assert client.get_verified_chain() is not None

    def test_shared_context_connections_keep_their_own_policy(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        shared_context = self._client_context(chain)

        # Connection 1 shares the context but carries a rejecting policy.
        rejecting_server = self._server_connection(chain)
        rejecting_client = Connection(
            shared_context, None, revocation=self._revoking_policy(chain)
        )
        with pytest.raises(SSLError):
            handshake_in_memory(rejecting_client, rejecting_server)

        # Connection 2 shares the same context and omits the policy: it works
        # exactly as before.
        plain_server = self._server_connection(chain)
        plain_client = Connection(shared_context, None)
        handshake_in_memory(plain_client, plain_server)
        assert len(plain_client.get_verified_chain() or []) == 3

        # Connection 3 shares the context with a healthy policy.
        healthy_server = self._server_connection(chain)
        healthy_client = Connection(
            shared_context, None, revocation=self._healthy_policy(chain)
        )
        handshake_in_memory(healthy_client, healthy_server)
        assert len(healthy_client.get_verified_chain() or []) == 3

    def test_socket_transport_policy(
        self,
        chain: tuple[tuple[PKey, X509], tuple[PKey, X509], tuple[PKey, X509]],
    ) -> None:
        (_root_key, root_certificate) = chain[0]
        (_intermediate_key, intermediate_certificate) = chain[1]
        (_server_key, server_certificate) = chain[2]

        def server_factory(socket: typing.Any) -> Connection:
            server_context = Context(SSLv23_METHOD)
            server_context.use_privatekey(chain[2][0])
            server_context.use_certificate(server_certificate)
            server_context.add_extra_chain_cert(
                intermediate_certificate.to_cryptography()
            )
            server = Connection(server_context, socket)
            server.set_accept_state()
            return server

        client_context = self._client_context(chain)
        policy = self._healthy_policy(chain)

        server_socket, client_socket = socket_pair()
        server = server_factory(server_socket)
        client = Connection(client_context, client_socket, revocation=policy)
        client.set_connect_state()
        handshake(client, server)
        assert len(client.get_verified_chain() or []) == 3

        client.setblocking(True)
        server.setblocking(True)
        client.send(b"socket-usage")
        assert server.recv(1024) == b"socket-usage"

        # A second socket pair with the revoking policy is locked down.
        rejecting_socket_server, rejecting_socket_client = socket_pair()
        rejecting_server = server_factory(rejecting_socket_server)
        rejecting_policy = RevocationPolicy(
            [
                (
                    root_certificate,
                    make_crl(
                        root_certificate,
                        chain[0][0],
                        revoked=[intermediate_certificate],
                    ),
                )
            ],
            at=datetime.datetime(2025, 1, 1, tzinfo=UTC),
        )
        rejecting_client = Connection(
            client_context,
            rejecting_socket_client,
            revocation=rejecting_policy,
        )
        rejecting_client.set_connect_state()
        with pytest.raises(SSLError):
            handshake(rejecting_client, rejecting_server)
        with pytest.raises(SSLError):
            rejecting_client.do_handshake()
