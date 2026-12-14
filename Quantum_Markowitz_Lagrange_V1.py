# Quantum_Markowitz_Lagrange 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum Markowitz-Lagrange V1
Loto 7/39

OSNOVNA IDEJA

    Četiri adaptivna prediktora uče različite istorijske
    uslovne raspodele.

    Svaki prediktor daje amplitudno stanje.

    Posle poznatog rezultata računaju se greške amplituda.
    Zajednička kovarijansa tih grešaka određuje koliko
    prediktori ponavljaju iste greške.

    Markowitz-Lagrange optimizacija:

        min a.T @ C @ a

    uz uslov:

        sum(a) = 1

    Rešenje pozitivno definitnog sistema:

        v = solve(C, ones)
        a = v / sum(v)

    Negativni koeficijenti su dozvoljeni.
    Ne nameću se veštački negativne vrednosti.

    Stabilizacija kovarijanse prema njenoj dijagonali
    bira se hronološkom validacijom.

KVANTNI DEO

    Pet kubita predstavlja 32 moguća binarna obrasca
    prisustva brojeva unutar grupe.

    Dva pomoćna kubita predstavljaju četiri prediktora.

    Qiskit prima amplitudno stanje koje sadrži sve
    prediktore i apsolutne vrednosti koeficijenata.

    DiagonalGate primenjuje znak koeficijenta kao fazu.

    Hadamard kapije nad pomoćnim kubitima stvaraju
    koherentnu superpoziciju prediktivnih amplituda.

    Izlazna grana pomoćnog registra 00 daje:

        amplitude(c) proporcionalna sum_j a_j * psi_j(c)

    Bornovo pravilo daje lokalnu raspodelu:

        q(c) = |amplitude(c)|^2 / sum_d |amplitude(d)|^2

    Qiskit operator se koristi u stvarnom računanju
    validacije, testa i NEXT predikcije.

    Grupni račun koristi tačnu matricu Qiskit kola.
    Direktni Statevector račun koristi se i za završni NEXT.

    Nema slučajnih merenja.
    Nema shot šuma.
    Nema klasičnog regresora iza kvantnog kola.
    Nema projekcije amplituda u 7 x 39.
    Nema matrice W, Ridge sloja ili klasifikatora.

PREDSTAVLJANJE KOMBINACIJE

    Grupa 1:   1..5
    Grupa 2:   6..10
    Grupa 3:  11..15
    Grupa 4:  16..20
    Grupa 5:  21..25
    Grupa 6:  26..30
    Grupa 7:  31..35
    Grupa 8:  36..39

    Svaka grupa predstavlja ceo obrazac prisustva.
    Ne postoji unapred propisan broj izabranih elemenata
    po grupi.

    Poslednja grupa koristi 16 aktivnih baznih stanja.

    Ovo nije predstavljanje kombinacije preko osam razmaka.

ZAJEDNIČKA RASPODELA

    Za kombinaciju S sa lokalnim maskama m_g:

        R(S) = proizvod_g q_g(m_g)

    Uslovljavanje na sedam izabranih brojeva:

        P(S) = R(S) / Z7

    Z7 se računa preko koeficijenta uz x^7 u proizvodu
    lokalnih generišućih polinoma.

    Normalizacija obuhvata sve kombinacije 7/39.

    Ograničenje najviše četiri uzastopna broja primenjuje
    se samo pri izboru NEXT odluke.

    Ne postoje filteri zbira, parnosti, zona, istorijskih
    ponavljanja ili rasporeda po grupama.

UČENJE

    Prediktor 0:
        Uslovna raspodela prema prethodnoj lokalnoj maski.

    Prediktor 1:
        Uslovna raspodela prema broju prisutnih elemenata
        prethodne lokalne maske.

    Prediktor 2:
        Uslovna raspodela prema promeni dve poslednje maske.

    Prediktor 3:
        Uslovna raspodela prema prethodnoj maski druge grupe.

    Svaki istorijski prelaz prvo daje predikciju.
    Stvarni rezultat se koristi tek posle te predikcije.

    Početna regularizacija procene prisustva pojedinačnih
    brojeva koristi Jeffreysove pseudobrojeve 0.5.
    To nije nametanje uniformne raspodele kombinacija.

    Lokalne empirijske raspodele koriste zajedničku osnovu
    naučenu iz do tada poznate istorije.

HRONOLOGIJA

    Prvih 70% prelaza:
        početno učenje i procena kovarijanse.

    Sledećih 15%:
        hronološka validacija stabilizacije kovarijanse.

    Poslednjih 15%:
        odvojeni test sa zaključanim hiperparametrom.

    Tokom validacije i testa lokalni prediktori se adaptiraju
    tek posle ocenjivanja svakog poznatog kola.
    Koeficijenti kombinovanja su fiksni unutar svakog bloka.

    Završna kovarijansa i lokalni prediktori obuhvataju
    svih N - 1 istorijskih prelaza.

OGRANIČENJE

    Minimalna varijansa odnosi se na linearno kombinovane
    greške amplituda pre kvantne normalizacije.

    Konačna raspodela je nelinearna.
    Zato se zasebno proverava preko NLL cele kombinacije.

    Neposredne zavisnosti konačne raspodele modeluju se
    unutar grupa. Uslov tačno sedam povezuje sve grupe.

OKRUŽENJE

    Python 3.11
    NumPy
    Qiskit 1.4.4
    Lokalni simulator
    M1, 16 GB RAM
"""

import hashlib
import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

DATA_QUBITS = 5
ANCILLA_QUBITS = 2
TOTAL_QUBITS = DATA_QUBITS + ANCILLA_QUBITS

STATE_COUNT = 2 ** DATA_QUBITS
EXPERT_COUNT = 2 ** ANCILLA_QUBITS

GROUP_WIDTHS = (5, 5, 5, 5, 5, 5, 5, 4)
GROUP_COUNT = len(GROUP_WIDTHS)

TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85
MIN_DRAWS = 100

SHRINKAGE_GRID = (
    0.0,
    0.001,
    0.01,
    0.05,
    0.15,
    0.35,
    0.65,
)

# Jačina osnove u lokalnim uslovnim raspodelama.
# To su efektivni brojevi prethodnih opservacija.
LOCAL_PRIOR_STRENGTH = 8.0
GLOBAL_PRIOR_STRENGTH = 4.0

QUANTUM_BATCH_SIZE = 128
NUMERICAL_TOLERANCE = 1e-10

MASKS = np.arange(STATE_COUNT, dtype=np.int64)

MASK_BITS = (
    (MASKS[:, None] >> np.arange(DATA_QUBITS)) & 1
).astype(np.int8)

MASK_COUNTS = MASK_BITS.sum(axis=1).astype(np.int64)

GROUP_INDICES = np.arange(GROUP_COUNT)

ACTIVE_MASKS = np.array(
    [
        MASKS < (1 << width)
        for width in GROUP_WIDTHS
    ],
    dtype=bool,
)

BIT_VALUES = 1 << np.arange(DATA_QUBITS)

MASK_COUNT_MATRIX = (
    MASK_COUNTS[:, None]
    == np.arange(DATA_QUBITS + 1)[None, :]
).astype(np.float64)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """
    CSV bez zaglavlja.
    Sedam različitih celih brojeva po redu.
    """
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)
            fields = [field.strip('"') for field in fields]

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )

            require(
                all(re.fullmatch(r"[+-]?\d+", item) for item in fields),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            values = tuple(int(item) for item in fields)

            require(
                all(1 <= value <= NUMBER_COUNT for value in values),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )

            require(
                len(set(values)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            rows.append(sorted(values))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def encode_draws(draws):
    """
    Svaku kombinaciju pretvara u osam lokalnih bit-maski.
    """
    n = len(draws)

    bits = np.zeros(
        (n, GROUP_COUNT * DATA_QUBITS),
        dtype=np.int8,
    )

    np.put_along_axis(
        bits,
        draws - 1,
        1,
        axis=1,
    )

    grouped = bits.reshape(n, GROUP_COUNT, DATA_QUBITS)

    masks = np.sum(
        grouped * BIT_VALUES[None, None, :],
        axis=2,
    ).astype(np.int64)

    require(
        np.all(MASK_COUNTS[masks].sum(axis=1) == PICK_COUNT),
        "Kodiranje nije sačuvalo sedam brojeva.",
    )

    require(
        np.all(masks[:, -1] < 16),
        "Poslednja grupa sadrži neaktivan broj.",
    )

    return masks


def decode_masks(masks, widths):
    """
    Inverzija lokalnog bit-kodiranja.
    """
    result = []
    offset = 0

    for mask, width in zip(masks, widths):
        mask = int(mask)

        require(
            0 <= mask < (1 << width),
            "Maska je van aktivnog opsega.",
        )

        for bit in range(width):
            if mask & (1 << bit):
                result.append(offset + bit + 1)

        offset += width

    return np.asarray(result, dtype=np.int64)


def longest_run(numbers):
    if len(numbers) == 0:
        return 0

    current = 1
    longest = 1

    for left, right in zip(numbers[:-1], numbers[1:]):
        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(longest, current)

    return longest


class AdaptiveExperts:
    """
    Četiri uslovna prediktora raspodele.

    Nijedna buduća maska ne ulazi u sopstvenu predikciju.
    """

    def __init__(self, first_masks):
        self.local_counts = np.zeros(
            (
                EXPERT_COUNT,
                GROUP_COUNT,
                STATE_COUNT,
                STATE_COUNT,
            ),
            dtype=np.float64,
        )

        self.unconditional_counts = np.zeros(
            (GROUP_COUNT, STATE_COUNT),
            dtype=np.float64,
        )

        self.presence_counts = MASK_BITS[first_masks].astype(
            np.float64
        )

        self.unconditional_counts[
            GROUP_INDICES,
            first_masks,
        ] += 1.0

        self.last = first_masks.copy()
        self.before_last = None

        self.draw_count = 1
        self.transition_count = 0

    def contexts(self):
        previous_change = (
            np.zeros(GROUP_COUNT, dtype=np.int64)
            if self.before_last is None
            else np.bitwise_xor(self.last, self.before_last)
        )

        other_group = np.roll(self.last, 1)

        result = np.stack(
            (
                self.last,
                MASK_COUNTS[self.last],
                previous_change,
                other_group,
            ),
            axis=0,
        )

        require(
            result.shape == (EXPERT_COUNT, GROUP_COUNT),
            "Neispravan oblik istorijskih konteksta.",
        )

        return result

    def learned_base(self):
        """
        Osnova se menja hronološki.

        Procena marginala koristi isključivo prethodna kola.
        Njihov proizvod daje pozitivnu početnu masu maskama.

        Empirijski brojači zatim uče raspodelu celih maski.
        """
        marginal = (
            self.presence_counts + 0.5
        ) / (self.draw_count + 1.0)

        bit_probability = np.where(
            MASK_BITS[None, :, :] == 1,
            marginal[:, None, :],
            1.0 - marginal[:, None, :],
        )

        # Peta pozicija poslednje grupe nije Loto broj.
        bit_probability[-1, :, -1] = 1.0

        independent_base = np.prod(
            bit_probability,
            axis=2,
        )

        independent_base = np.where(
            ACTIVE_MASKS,
            independent_base,
            0.0,
        )

        independent_base /= independent_base.sum(
            axis=1,
            keepdims=True,
        )

        base = (
            self.unconditional_counts
            + GLOBAL_PRIOR_STRENGTH * independent_base
        ) / (
            self.draw_count + GLOBAL_PRIOR_STRENGTH
        )

        require(
            np.allclose(
                base.sum(axis=1),
                1.0,
                atol=1e-12,
            ),
            "Osnovna raspodela nije normalizovana.",
        )

        return base

    def predict_amplitudes(self):
        """
        Rezultat ima oblik:

            grupa, prediktor, amplituda

        Svaki lokalni prediktor daje normalizovano stanje.
        """
        contexts = self.contexts()
        base = self.learned_base()

        selected_counts = self.local_counts[
            np.arange(EXPERT_COUNT)[:, None],
            GROUP_INDICES[None, :],
            contexts,
        ]

        totals = selected_counts.sum(
            axis=2,
            keepdims=True,
        )

        probability = (
            selected_counts
            + LOCAL_PRIOR_STRENGTH * base[None, :, :]
        ) / (
            totals + LOCAL_PRIOR_STRENGTH
        )

        amplitudes = np.sqrt(
            probability.transpose(1, 0, 2)
        )

        require(
            np.isfinite(amplitudes).all(),
            "Prediktivna stanja nisu konačna.",
        )

        require(
            np.allclose(
                np.sum(amplitudes ** 2, axis=2),
                1.0,
                atol=1e-11,
            ),
            "Prediktivna stanja nisu normalizovana.",
        )

        return amplitudes

    def observe(self, target_masks):
        """
        Poziva se tek posle formiranja predikcije.
        """
        contexts = self.contexts()

        for expert in range(EXPERT_COUNT):
            self.local_counts[
                expert,
                GROUP_INDICES,
                contexts[expert],
                target_masks,
            ] += 1.0

        self.unconditional_counts[
            GROUP_INDICES,
            target_masks,
        ] += 1.0

        self.presence_counts += MASK_BITS[target_masks]

        self.before_last = self.last.copy()
        self.last = target_masks.copy()

        self.draw_count += 1
        self.transition_count += 1


class ErrorCovariance:
    """
    Hronološka kovarijansa vektorskih grešaka amplituda.

    Za svaki prelaz:

        e_j = psi_j - stvarno bazno stanje

    Koristi se centrirana kovarijansa:

        C_ij = prosečan skalarni proizvod
               centriranih grešaka prediktora i i j.

    Welfordov postupak izbegava čuvanje svih grešaka.
    """

    def __init__(self):
        self.count = 0

        self.mean = np.zeros(
            (EXPERT_COUNT, GROUP_COUNT * STATE_COUNT),
            dtype=np.float64,
        )

        self.scatter = np.zeros(
            (EXPERT_COUNT, EXPERT_COUNT),
            dtype=np.float64,
        )

    def update(self, amplitudes, target_masks):
        target = np.zeros(
            (GROUP_COUNT, STATE_COUNT),
            dtype=np.float64,
        )

        target[GROUP_INDICES, target_masks] = 1.0

        errors = (
            amplitudes.transpose(1, 0, 2)
            - target[None, :, :]
        ).reshape(EXPERT_COUNT, -1)

        self.count += 1

        difference = errors - self.mean
        self.mean += difference / self.count

        updated_difference = errors - self.mean

        self.scatter += (
            difference @ updated_difference.T
        ) / GROUP_COUNT

    def matrix(self):
        require(
            self.count >= 2,
            "Za kovarijansu su potrebna najmanje dva prelaza.",
        )

        covariance = self.scatter / (self.count - 1)
        covariance = 0.5 * (
            covariance + covariance.T
        )

        require(
            np.isfinite(covariance).all(),
            "Kovarijansa sadrži neispravne vrednosti.",
        )

        eigenvalues = np.linalg.eigvalsh(covariance)

        require(
            np.min(eigenvalues) >= -1e-9,
            "Kovarijansa nije pozitivno semidefinitna.",
        )

        return covariance


def markowitz_lagrange(covariance, shrinkage):
    """
    Minimalna varijansa bez zabrane negativnih koeficijenata.

    Stabilizacija:

        C_s = (1-s) C + s diag(C)

    Nema Ridge regresije.
    """
    require(
        0.0 <= shrinkage <= 1.0,
        "Neispravna stabilizacija kovarijanse.",
    )

    diagonal = np.diag(np.diag(covariance))

    stabilized = (
        (1.0 - shrinkage) * covariance
        + shrinkage * diagonal
    )

    eigenvalues = np.linalg.eigvalsh(stabilized)
    largest = float(np.max(eigenvalues))
    smallest = float(np.min(eigenvalues))

    require(
        largest > 0.0,
        "Kovarijansa nema pozitivnu varijansu.",
    )

    # Numerički neodređen kandidat ne koristi se za predikciju.
    if smallest <= largest * 1e-12:
        return None

    ones = np.ones(EXPERT_COUNT, dtype=np.float64)

    solution = np.linalg.solve(stabilized, ones)
    denominator = float(ones @ solution)

    require(
        np.isfinite(denominator) and denominator > 0.0,
        "Lagranžova normalizacija nije ispravna.",
    )

    coefficients = solution / denominator

    require(
        np.isfinite(coefficients).all(),
        "Markowitzevi koeficijenti nisu konačni.",
    )

    require(
        np.isclose(
            coefficients.sum(),
            1.0,
            atol=1e-9,
            rtol=0.0,
        ),
        "Koeficijenti nemaju zbir jedan.",
    )

    # KKT uslov stacionarnosti.
    lagrange_value = 1.0 / denominator
    residual = stabilized @ coefficients - lagrange_value * ones

    require(
        np.linalg.norm(residual)
        <= 1e-8 * max(1.0, abs(lagrange_value)),
        "Lagranžov uslov stacionarnosti nije ispunjen.",
    )

    return coefficients


class QuantumInterference:
    """
    Koherentno kombinovanje četiri amplitudna prediktora.

    Redosled registra u Qiskitu:

        kubiti 0..4: lokalna maska
        kubiti 5..6: oznaka prediktora

    Početno stanje:

        sum_j |a_j| / ||a||_2 * |j> |psi_j>

    Fazna kapija dodaje znak a_j.
    Hadamardove kapije stvaraju interferenciju.

    Grana 00:

        sum_j a_j |psi_j> / (2 ||a||_2)

    Kvantna verovatnoća grane 00 proverava se pre uslovljavanja.
    """

    def __init__(self, coefficients):
        self.coefficients = np.asarray(
            coefficients,
            dtype=np.float64,
        )

        require(
            self.coefficients.shape == (EXPERT_COUNT,),
            "Neispravan broj koeficijenata prediktora.",
        )

        norm = float(np.linalg.norm(self.coefficients))

        require(
            norm > 0.0 and np.isfinite(norm),
            "Neispravna norma koeficijenata.",
        )

        self.magnitude = np.abs(
            self.coefficients
        ) / norm

        signs = np.where(
            self.coefficients < 0.0,
            -1.0,
            1.0,
        ).astype(np.complex128)

        self.ancilla_circuit = QuantumCircuit(
            ANCILLA_QUBITS
        )

        self.ancilla_circuit.append(
            DiagonalGate(signs.tolist()),
            range(ANCILLA_QUBITS),
        )

        for qubit in range(ANCILLA_QUBITS):
            self.ancilla_circuit.h(qubit)

        self.circuit = QuantumCircuit(TOTAL_QUBITS)

        self.circuit.compose(
            self.ancilla_circuit,
            qubits=list(
                range(DATA_QUBITS, TOTAL_QUBITS)
            ),
            inplace=True,
        )

        # Direktno se koristi izlazni red Qiskit operatora.
        # Operator deluje na pomoćni registar.
        self.ancilla_operator = np.asarray(
            Operator(self.ancilla_circuit).data,
            dtype=np.complex128,
        )

        require(
            np.allclose(
                self.ancilla_operator.conj().T
                @ self.ancilla_operator,
                np.eye(EXPERT_COUNT),
                atol=1e-10,
            ),
            "Operator kvantne interferencije nije unitaran.",
        )

    @staticmethod
    def normalize_output(output):
        mass = np.abs(output) ** 2
        branch_probability = mass.sum(
            axis=-1,
            keepdims=True,
        )

        require(
            np.isfinite(branch_probability).all(),
            "Neispravna masa kvantne grane.",
        )

        require(
            np.all(branch_probability > 1e-14),
            "Destruktivna interferencija poništila je izlaznu granu.",
        )

        require(
            np.all(branch_probability <= 1.0 + 1e-9),
            "Verovatnoća kvantne grane prelazi jedan.",
        )

        probability = mass / branch_probability

        require(
            np.allclose(
                probability.sum(axis=-1),
                1.0,
                atol=1e-10,
            ),
            "Kvantna izlazna raspodela nije normalizovana.",
        )

        return probability, branch_probability[..., 0]

    def batch(self, amplitudes):
        """
        Tačna grupna primena Qiskit operatora.

        Nema aproksimacije preko regresionog modela.
        """
        amplitudes = np.asarray(amplitudes)

        require(
            amplitudes.shape[-2:] == (
                EXPERT_COUNT,
                STATE_COUNT,
            ),
            "Neispravan oblik amplitudnih ulaza.",
        )

        prepared = (
            amplitudes
            * self.magnitude[:, None]
        )

        output = np.einsum(
            "j,...jc->...c",
            self.ancilla_operator[0],
            prepared,
            optimize=False,
        )

        return self.normalize_output(output)

    def direct(self, amplitudes):
        """
        Direktna Statevector simulacija završnog NEXT kola.
        """
        probabilities = []
        branch_masses = []

        for group in range(len(amplitudes)):
            initial = (
                self.magnitude[:, None]
                * amplitudes[group]
            ).reshape(-1).astype(np.complex128)

            require(
                np.isclose(
                    np.vdot(initial, initial).real,
                    1.0,
                    atol=1e-10,
                ),
                "Početno stanje Qiskit kola nije normalizovano.",
            )

            state = Statevector(initial).evolve(
                self.circuit
            )

            output = state.data.reshape(
                EXPERT_COUNT,
                STATE_COUNT,
            )[0]

            probability, mass = self.normalize_output(output)

            probabilities.append(probability)
            branch_masses.append(float(mass))

        return (
            np.asarray(probabilities),
            np.asarray(branch_masses),
        )


def validate_local_distribution(probability, widths):
    require(
        np.isfinite(probability).all()
        and np.all(probability >= 0.0),
        "Lokalna raspodela ima neispravne mase.",
    )

    require(
        np.allclose(
            probability.sum(axis=-1),
            1.0,
            atol=1e-10,
            rtol=0.0,
        ),
        "Lokalne raspodele nisu normalizovane.",
    )

    for group, width in enumerate(widths):
        active = 1 << width

        if active < STATE_COUNT:
            require(
                np.all(
                    probability[..., group, active:] <= 1e-14
                ),
                "Postoji masa na neaktivnim brojevima.",
            )


def partition_function(
    probability,
    widths=GROUP_WIDTHS,
    pick_count=PICK_COUNT,
):
    """
    Tačna normalizacija preko generišućih polinoma.

    Za svaku grupu:

        F_g(x) = sum_m q_g(m) x^popcount(m)

    Z_k je koeficijent uz x^k u proizvodu F_g(x).
    """
    probability = np.asarray(
        probability,
        dtype=np.float64,
    )

    if probability.ndim == 2:
        probability = probability[None, :, :]

    require(
        probability.shape[1:] == (
            len(widths),
            STATE_COUNT,
        ),
        "Neispravan oblik zajedničke raspodele.",
    )

    require(
        0 <= pick_count <= sum(widths),
        "Neispravan broj izabranih elemenata.",
    )

    validate_local_distribution(probability, widths)

    count_probability = probability @ MASK_COUNT_MATRIX

    n = len(probability)

    coefficients = np.zeros(
        (n, pick_count + 1),
        dtype=np.float64,
    )
    coefficients[:, 0] = 1.0

    for group, width in enumerate(widths):
        updated = np.zeros_like(coefficients)

        for count in range(min(width, pick_count) + 1):
            updated[:, count:] += (
                coefficients[:, :pick_count + 1 - count]
                * count_probability[:, group, count, None]
            )

        coefficients = updated

    result = coefficients[:, pick_count]

    require(
        np.isfinite(result).all()
        and np.all(result >= 0.0)
        and np.all(result <= 1.0 + 1e-9),
        "Neispravna normalizaciona konstanta.",
    )

    return result


def mask_properties(width, max_run):
    """
    Dozvoljeni prelazi između završnih uzastopnih nizova.

    Proverava i niz koji prelazi granicu dve grupe.
    """
    properties = []

    for mask in range(1 << width):
        count = int(MASK_COUNTS[mask])
        ending_runs = []

        for previous_run in range(max_run + 1):
            current = previous_run
            allowed = True

            for bit in range(width):
                if mask & (1 << bit):
                    current += 1

                    if current > max_run:
                        allowed = False
                        break
                else:
                    current = 0

            ending_runs.append(
                current if allowed else -1
            )

        properties.append(
            (mask, count, tuple(ending_runs))
        )

    return properties


@dataclass
class MapResult:
    numbers: np.ndarray
    masks: tuple
    log_probability: float
    normalization: float


def decode_maximum(
    probability,
    widths=GROUP_WIDTHS,
    pick_count=PICK_COUNT,
    max_run=MAX_CONSECUTIVE,
):
    """
    Tačan dozvoljeni maksimum proizvoda lokalnih raspodela.

    Stanje:
        broj izabranih elemenata;
        dužina završnog uzastopnog niza.

    Za isto stanje zadržava se putanja najveće log mase.
    """
    probability = np.asarray(
        probability,
        dtype=np.float64,
    )

    validate_local_distribution(probability, widths)

    normalization = float(
        partition_function(
            probability,
            widths,
            pick_count,
        )[0]
    )

    require(
        normalization > 0.0,
        "Model nema pozitivnu masu za zadati broj elemenata.",
    )

    states = {
        (0, 0): (0.0, ())
    }

    with np.errstate(divide="ignore"):
        log_probability = np.log(probability)

    for group, width in enumerate(widths):
        properties = mask_properties(
            width,
            max_run,
        )

        updated = {}
        remaining_capacity = sum(widths[group + 1:])

        for (selected, run), (score, path) in states.items():
            for mask, count, ending_runs in properties:
                following_run = ending_runs[run]

                if following_run < 0:
                    continue

                following_selected = selected + count

                if following_selected > pick_count:
                    continue

                if (
                    following_selected + remaining_capacity
                    < pick_count
                ):
                    continue

                local = float(
                    log_probability[group, mask]
                )

                if not math.isfinite(local):
                    continue

                candidate_score = score + local
                key = (
                    following_selected,
                    following_run,
                )

                previous = updated.get(key)

                if (
                    previous is None
                    or candidate_score > previous[0]
                ):
                    updated[key] = (
                        candidate_score,
                        path + (mask,),
                    )

        require(
            len(updated) > 0,
            "Dekoder nema dozvoljenu putanju.",
        )

        states = updated

    finalists = [
        value
        for (selected, _), value in states.items()
        if selected == pick_count
    ]

    require(
        len(finalists) > 0,
        "Ne postoji dozvoljena završna kombinacija.",
    )

    best_score, best_masks = max(
        finalists,
        key=lambda item: item[0],
    )

    numbers = decode_masks(best_masks, widths)

    require(
        len(numbers) == pick_count
        and len(np.unique(numbers)) == pick_count,
        "Dekoder nije vratio traženi broj različitih elemenata.",
    )

    require(
        longest_run(numbers) <= max_run,
        "Dekoder je prekršio ograničenje uzastopnih brojeva.",
    )

    reconstructed = math.fsum(
        float(log_probability[group, mask])
        for group, mask in enumerate(best_masks)
    )

    require(
        np.isclose(
            reconstructed,
            best_score,
            atol=1e-10,
            rtol=0.0,
        ),
        "Rekonstruisana masa maksimuma nije dosledna.",
    )

    conditional_log_probability = (
        best_score - math.log(normalization)
    )

    require(
        conditional_log_probability <= 1e-8,
        "Verovatnoća izabrane kombinacije prelazi jedan.",
    )

    return MapResult(
        numbers=numbers,
        masks=best_masks,
        log_probability=conditional_log_probability,
        normalization=normalization,
    )


@dataclass
class Metrics:
    count: int
    nll: float
    zero_mass: int


def evaluate(amplitudes, targets, coefficients):
    """
    NLL cele stvarno izvučene kombinacije.

    Ne koristi se ograničenje uzastopnih brojeva
    za menjanje istorijskih rezultata.
    """
    mixer = QuantumInterference(coefficients)

    n = len(targets)

    require(
        n > 0 and len(amplitudes) == n,
        "Neispravan evaluacioni skup.",
    )

    total_loss = 0.0
    zero_mass = 0

    for start in range(0, n, QUANTUM_BATCH_SIZE):
        stop = min(
            start + QUANTUM_BATCH_SIZE,
            n,
        )

        probability, _ = mixer.batch(
            amplitudes[start:stop]
        )

        normalization = partition_function(probability)

        require(
            np.all(normalization > 0.0),
            "Nema pozitivne mase za sedam brojeva.",
        )

        actual = targets[start:stop]

        chosen = np.take_along_axis(
            probability,
            actual[:, :, None],
            axis=2,
        )[:, :, 0]

        zero_mass += int(
            np.count_nonzero(
                np.any(chosen == 0.0, axis=1)
            )
        )

        with np.errstate(divide="ignore"):
            losses = (
                np.log(normalization)
                - np.log(chosen).sum(axis=1)
            )

        require(
            not np.isnan(losses).any()
            and np.min(losses) >= -1e-8,
            "Neispravna logaritamska greška.",
        )

        total_loss += float(np.sum(losses))

    return Metrics(
        count=n,
        nll=total_loss / n,
        zero_mass=zero_mass,
    )


def print_metrics(label, metrics):
    print(
        f"{label}: NLL {metrics.nll:.6f}"
        f" | kola {metrics.count}"
    )

    if metrics.zero_mass:
        print(
            f"{label}: nulta masa stvarnog ishoda "
            f"{metrics.zero_mass} puta."
        )


def chronological_block(
    experts,
    covariance,
    masks,
    start,
    stop,
    save_predictions,
):
    """
    Prelaz t:
        poznata kola do t;
        predikcija;
        stvarno kolo t + 1;
        korekcija.

    Sačuvana prediktivna stanja nikada se naknadno ne menjaju.

    Za blok evaluacije koeficijenti kombinovanja računaju se
    iz snimka kovarijanse pre početka tog bloka.
    """
    require(
        experts.transition_count == start
        and covariance.count == start,
        "Narušena je hronologija učenja.",
    )

    if save_predictions:
        predictions = np.empty(
            (
                stop - start,
                GROUP_COUNT,
                EXPERT_COUNT,
                STATE_COUNT,
            ),
            dtype=np.float64,
        )
    else:
        predictions = None

    for transition in range(start, stop):
        amplitudes = experts.predict_amplitudes()

        if save_predictions:
            predictions[transition - start] = amplitudes

        # Tek sada je dozvoljeno koristiti stvarni rezultat.
        target = masks[transition + 1]

        covariance.update(
            amplitudes,
            target,
        )

        experts.observe(target)

    require(
        experts.transition_count == stop
        and covariance.count == stop,
        "Broj obrađenih prelaza nije ispravan.",
    )

    return predictions


def internal_checks():
    """
    Ugrađene determinističke provere.
    Izvršavaju se tek pri korisnikovom pokretanju programa.
    """

    # Provera indeksiranja svih lokalnih maski.
    for mask in range(32):
        values = decode_masks((mask,), (5,))

        reconstructed = sum(
            1 << (int(value) - 1)
            for value in values
        )

        require(
            reconstructed == mask,
            "Lokalno bit-kodiranje nije bijektivno.",
        )

    # Provera Lagranžovog rešenja sa poznatom dijagonalom.
    diagonal_covariance = np.diag(
        [1.0, 2.0, 4.0, 8.0]
    )

    calculated = markowitz_lagrange(
        diagonal_covariance,
        0.0,
    )

    expected = 1.0 / np.diag(diagonal_covariance)
    expected /= expected.sum()

    require(
        np.allclose(calculated, expected, atol=1e-12),
        "Lagranžovo rešenje dijagonalnog primera nije tačno.",
    )

    # Primer u kojem optimalno rešenje zahteva negativan koeficijent.
    signed_covariance = np.array(
        [
            [1.0, 1.5, 0.0, 0.0],
            [1.5, 4.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
        ],
        dtype=np.float64,
    )

    signed_coefficients = markowitz_lagrange(
        signed_covariance,
        0.0,
    )

    require(
        signed_coefficients is not None
        and np.any(signed_coefficients < 0.0),
        "Negativni Markowitzevi koeficijenti nisu očuvani.",
    )

    # Provera singularnog slučaja.
    singular = np.ones(
        (EXPERT_COUNT, EXPERT_COUNT),
        dtype=np.float64,
    )

    require(
        markowitz_lagrange(singular, 0.0) is None,
        "Singularna kovarijansa nije prepoznata.",
    )

    require(
        markowitz_lagrange(singular, 0.1) is not None,
        "Stabilizacija singularne kovarijanse nije uspela.",
    )

    first_draw = np.array(
        [[1, 6, 11, 16, 21, 26, 39]],
        dtype=np.int64,
    )

    first_masks = encode_draws(first_draw)[0]
    experts = AdaptiveExperts(first_masks)

    amplitudes = experts.predict_amplitudes()

    # Deterministički različita stanja za proveru interferencije.
    for expert in range(EXPERT_COUNT):
        for group, width in enumerate(GROUP_WIDTHS):
            active = 1 << width
            positions = np.arange(active, dtype=np.float64)

            values = (
                1.0
                + np.sin(
                    (expert + 1) * (positions + 1) * 0.17
                    + group * 0.11
                ) ** 2
            )

            amplitudes[group, expert] = 0.0

            amplitudes[group, expert, :active] = (
                values / np.linalg.norm(values)
            )

    mixer = QuantumInterference(
        signed_coefficients
    )

    batch_probability, batch_mass = mixer.batch(
        amplitudes
    )

    direct_probability, direct_mass = mixer.direct(
        amplitudes
    )

    require(
        np.allclose(
            batch_probability,
            direct_probability,
            atol=1e-10,
        ),
        "Grupna evolucija se razlikuje od Statevector simulacije.",
    )

    require(
        np.allclose(
            batch_mass,
            direct_mass,
            atol=1e-10,
        ),
        "Mase kvantne grane nisu dosledne.",
    )

    # Nezavisan analitički račun očekivane interferencije.
    reference_amplitudes = np.einsum(
        "j,gjc->gc",
        signed_coefficients,
        amplitudes,
    )

    reference_probability = np.abs(
        reference_amplitudes
    ) ** 2

    reference_probability /= reference_probability.sum(
        axis=1,
        keepdims=True,
    )

    require(
        np.allclose(
            direct_probability,
            reference_probability,
            atol=1e-10,
        ),
        "Qiskit kolo ne ostvaruje potpisanu interferenciju.",
    )

    unsigned = np.abs(signed_coefficients)
    unsigned /= unsigned.sum()

    unsigned_probability, _ = QuantumInterference(
        unsigned
    ).direct(amplitudes)

    require(
        np.max(
            np.abs(
                unsigned_probability - direct_probability
            )
        ) > 1e-8,
        "Promena znaka koeficijenta nema očekivani uticaj.",
    )

    # Nezavisna provera normalizacije i maksimuma
    # na malom prostoru od devet brojeva.
    small_widths = (5, 4)
    small_pick = 5
    small_max_run = 3

    small_probability = np.zeros(
        (2, STATE_COUNT),
        dtype=np.float64,
    )

    for group, width in enumerate(small_widths):
        active = 1 << width
        positions = np.arange(active, dtype=np.float64)

        values = (
            0.2
            + (positions + 1.0) ** 1.2
            + np.cos(positions * 0.37 + group) ** 2
        )

        small_probability[group, :active] = (
            values / values.sum()
        )

    mass_terms = []
    best_allowed = -np.inf

    for row in combinations(range(1, 10), small_pick):
        left_mask = sum(
            1 << (value - 1)
            for value in row
            if value <= 5
        )

        right_mask = sum(
            1 << (value - 6)
            for value in row
            if value > 5
        )

        mass = (
            small_probability[0, left_mask]
            * small_probability[1, right_mask]
        )

        mass_terms.append(float(mass))

        if longest_run(row) <= small_max_run:
            best_allowed = max(best_allowed, float(mass))

    brute_normalization = math.fsum(mass_terms)

    computed_normalization = float(
        partition_function(
            small_probability,
            small_widths,
            small_pick,
        )[0]
    )

    require(
        np.isclose(
            computed_normalization,
            brute_normalization,
            atol=1e-12,
            rtol=0.0,
        ),
        "Normalizacija se razlikuje od potpune enumeracije.",
    )

    small_result = decode_maximum(
        small_probability,
        small_widths,
        small_pick,
        small_max_run,
    )

    require(
        np.isclose(
            math.exp(small_result.log_probability),
            best_allowed / brute_normalization,
            atol=1e-12,
            rtol=0.0,
        ),
        "Dekoder nije izabrao globalni dozvoljeni maksimum.",
    )

    empty_mass = float(
        partition_function(
            small_probability,
            small_widths,
            0,
        )[0]
    )

    require(
        np.isclose(
            empty_mass,
            small_probability[0, 0]
            * small_probability[1, 0],
            atol=1e-12,
        ),
        "Granični slučaj praznog izbora nije ispravan.",
    )

    require(
        longest_run([3, 4, 5, 6, 9, 15, 32]) == 4
        and longest_run([3, 4, 5, 6, 7, 15, 32]) == 5,
        "Provera uzastopnih brojeva nije ispravna.",
    )

    # Provera hronologije i Welfordove kovarijanse.
    check_draws = np.array(
        [
            [1, 6, 11, 16, 21, 26, 39],
            [2, 7, 12, 17, 22, 27, 38],
            [3, 8, 13, 18, 23, 28, 37],
            [4, 9, 14, 19, 24, 29, 36],
            [5, 10, 15, 20, 25, 30, 35],
            [1, 8, 14, 17, 26, 31, 39],
        ],
        dtype=np.int64,
    )

    check_masks = encode_draws(check_draws)

    first_model = AdaptiveExperts(check_masks[0])
    first_covariance = ErrorCovariance()

    full_predictions = chronological_block(
        first_model,
        first_covariance,
        check_masks,
        0,
        len(check_masks) - 1,
        True,
    )

    prefix_model = AdaptiveExperts(check_masks[0])
    prefix_covariance = ErrorCovariance()

    prefix_predictions = chronological_block(
        prefix_model,
        prefix_covariance,
        check_masks[:4],
        0,
        3,
        True,
    )

    require(
        np.allclose(
            full_predictions[:3],
            prefix_predictions,
            atol=1e-12,
        ),
        "Buduća kola menjaju ranije predikcije.",
    )

    target_states = np.eye(STATE_COUNT)[check_masks[1:]]

    errors = (
        full_predictions.transpose(0, 2, 1, 3)
        - target_states[:, None, :, :]
    ).reshape(
        len(check_masks) - 1,
        EXPERT_COUNT,
        -1,
    )

    centered = errors - errors.mean(axis=0, keepdims=True)

    direct_covariance = np.einsum(
        "tif,tjf->ij",
        centered,
        centered,
    ) / (
        (len(centered) - 1) * GROUP_COUNT
    )

    require(
        np.allclose(
            first_covariance.matrix(),
            direct_covariance,
            atol=1e-11,
        ),
        "Hronološka kovarijansa se razlikuje od direktnog računa.",
    )


def run_file(path):
    draws = read_draws(path)
    masks = encode_draws(draws)

    transition_count = len(draws) - 1

    train_end = int(
        TRAIN_FRACTION * transition_count
    )

    valid_end = int(
        VALID_END_FRACTION * transition_count
    )

    require(
        2 <= train_end < valid_end < transition_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    experts = AdaptiveExperts(masks[0])
    covariance = ErrorCovariance()

    # 1. Početno hronološko učenje.
    chronological_block(
        experts,
        covariance,
        masks,
        0,
        train_end,
        False,
    )

    train_covariance = covariance.matrix().copy()

    # 2. Validaciona prediktivna stanja.
    #
    # Svako stanje sačuvano je pre posmatranja svog cilja.
    # Sve varijante koriste isti snimak trening kovarijanse.
    validation_states = chronological_block(
        experts,
        covariance,
        masks,
        train_end,
        valid_end,
        True,
    )

    validation_targets = masks[
        train_end + 1:valid_end + 1
    ]

    # Snimak za kasniji test ne uključuje nijedan test cilj.
    pretest_covariance = covariance.matrix().copy()

    candidates = []

    for shrinkage in SHRINKAGE_GRID:
        coefficients = markowitz_lagrange(
            train_covariance,
            shrinkage,
        )

        if coefficients is None:
            continue

        try:
            metrics = evaluate(
                validation_states,
                validation_targets,
                coefficients,
            )
        except ValueError as error:
            if DETAILS:
                print(
                    f"Odbačen kandidat {shrinkage:g}: {error}"
                )
            continue

        if math.isfinite(metrics.nll):
            candidates.append(
                (metrics.nll, shrinkage, metrics)
            )

    require(
        len(candidates) > 0,
        "Validacija nije pronašla stabilan model.",
    )

    candidates.sort(
        key=lambda item: (item[0], item[1])
    )

    _, best_shrinkage, validation_metrics = candidates[0]

    del validation_states

    # 3. Odvojeni test.
    # Izabrana stabilizacija ostaje zaključana.
    test_coefficients = markowitz_lagrange(
        pretest_covariance,
        best_shrinkage,
    )

    require(
        test_coefficients is not None,
        "Test kovarijansa je singularna pri izabranom parametru.",
    )

    test_states = chronological_block(
        experts,
        covariance,
        masks,
        valid_end,
        transition_count,
        True,
    )

    test_targets = masks[valid_end + 1:]

    test_metrics = evaluate(
        test_states,
        test_targets,
        test_coefficients,
    )

    del test_states

    # 4. Završno stanje je nastalo hronološkim prolaskom
    # kroz sve raspoložive istorijske prelaze.
    require(
        covariance.count == transition_count
        and experts.transition_count == transition_count
        and experts.draw_count == len(draws),
        "Završno učenje nije obuhvatilo celu istoriju.",
    )

    final_covariance = covariance.matrix()

    final_coefficients = markowitz_lagrange(
        final_covariance,
        best_shrinkage,
    )

    require(
        final_coefficients is not None,
        "Završna kovarijansa je singularna.",
    )

    final_amplitudes = experts.predict_amplitudes()

    final_mixer = QuantumInterference(
        final_coefficients
    )

    # Završni izlaz direktno iz Qiskit Statevector simulacije.
    next_probability, branch_masses = final_mixer.direct(
        final_amplitudes
    )

    # Provera istog modela u grupnom računu.
    batch_probability, batch_masses = final_mixer.batch(
        final_amplitudes
    )

    require(
        np.allclose(
            next_probability,
            batch_probability,
            atol=1e-10,
            rtol=0.0,
        )
        and np.allclose(
            branch_masses,
            batch_masses,
            atol=1e-10,
            rtol=0.0,
        ),
        "Direktna NEXT simulacija se razlikuje od grupnog računa.",
    )

    validate_local_distribution(
        next_probability,
        GROUP_WIDTHS,
    )

    # 5. Tačan dozvoljeni maksimum zajedničke raspodele.
    result = decode_maximum(next_probability)

    next_numbers = result.numbers

    require(
        len(next_numbers) == PICK_COUNT
        and len(np.unique(next_numbers)) == PICK_COUNT,
        "NEXT nema sedam različitih brojeva.",
    )

    require(
        np.all(
            (next_numbers >= 1)
            & (next_numbers <= NUMBER_COUNT)
        ),
        "NEXT sadrži broj van opsega 1–39.",
    )

    require(
        longest_run(next_numbers) <= MAX_CONSECUTIVE,
        "NEXT ima više od četiri uzastopna broja.",
    )

    # Neograničeni maksimum služi proveri degeneracije.
    # Ne koristi se za izmenu naučenih verovatnoća.
    unrestricted = decode_maximum(
        next_probability,
        max_run=PICK_COUNT,
    )

    repeated = bool(
        np.any(
            np.all(
                draws == next_numbers[None, :],
                axis=1,
            )
        )
    )

    print_metrics("Validacija", validation_metrics)
    print_metrics("Test", test_metrics)

    print(
        "NEXT:",
        " ".join(
            f"{int(number):02d}"
            for number in next_numbers
        ),
    )

    if DETAILS:
        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transition_count}"
        )

        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transition_count - valid_end}"
        )

        print(
            f"Stabilizacija kovarijanse: {best_shrinkage:g}"
        )

        print(
            "Markowitz koeficijenti:",
            " ".join(
                f"{value:+.6f}"
                for value in final_coefficients
            ),
        )

        print(
            "Negativnih koeficijenata:",
            int(np.count_nonzero(final_coefficients < 0.0)),
        )

        print(
            f"Zbir koeficijenata: "
            f"{final_coefficients.sum():.12f}"
        )

        print(
            f"Minimalna masa pomoćne grane 00: "
            f"{np.min(branch_masses):.10f}"
        )

        print(
            f"Normalizaciona konstanta Z7: "
            f"{result.normalization:.12f}"
        )

        print(
            f"Masa NEXT unutar modela: "
            f"{math.exp(result.log_probability):.12g}"
        )

        print(
            "NEXT postoji u istoriji:",
            "DA" if repeated else "NE",
        )

        if longest_run(unrestricted.numbers) > MAX_CONSECUTIVE:
            print(
                "Neograničeni maksimum ima predug uzastopni niz."
            )
            print(
                "NEXT je dozvoljeni maksimum iste raspodele."
            )

        if next_numbers[-1] - next_numbers[0] <= 10:
            print(
                "Dijagnostika: izrazito grupisana NEXT kombinacija."
            )

    return {
        "file": path.name,
        "next": tuple(
            int(number) for number in next_numbers
        ),
        "history_hash": hashlib.sha256(
            draws.tobytes()
        ).hexdigest(),
        "probability": next_probability.copy(),
        "coefficients": final_coefficients.copy(),
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(
            result["next"],
            [],
        ).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(
                item["file"] for item in group
            ),
        )

        hashes = {
            item["history_hash"] for item in group
        }

        if len(hashes) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju.")

        reference = group[0]

        same_probability = all(
            np.allclose(
                reference["probability"],
                item["probability"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        same_coefficients = all(
            np.allclose(
                reference["coefficients"],
                item["coefficients"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        if same_probability:
            print(
                "Završne raspodele su jednake."
                " Potreban je detaljniji pregled."
            )
        else:
            print(
                "Završne raspodele se razlikuju."
                " Isti maksimum ostaje nepromenjen."
            )

        if DETAILS:
            print(
                "Jednaki Markowitz koeficijenti:",
                "DA" if same_coefficients else "NE",
            )


def main():
    print("Quantum Markowitz–Lagrange V1")
    print("4 prediktora | minimalna varijansa | kvantna interferencija")
    print("NLL cele kombinacije: niže je bolje.")

    internal_checks()

    if DETAILS:
        print("Ugrađene matematičke i kvantne provere: prošle.")

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(run_file(path))

        except Exception as error:
            failures.append(path.name)

            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum Markowitz-Lagrange V1
4 prediktora | minimalna varijansa | kvantna interferencija
NLL cele kombinacije: niže je bolje.

loto7_4736_k99.csv
Validacija: NLL 16.690515 | kola 710
Test: NLL 16.678283 | kola 711
NEXT: 07 09 13 24 28 31 37

loto7_4736_k99_loto_2990.csv
Validacija: NLL 16.726979 | kola 448
Test: NLL 16.767924 | kola 449
NEXT: 11 12 14 15 23 33 34

loto7_4736_k99_loto_plus_1746.csv
Validacija: NLL 16.945632 | kola 262
Test: NLL 16.869229 | kola 262
NEXT: 07 09 31 33 34 35 38
"""



"""
Osnovni princip je optimizacija zajedničkog rezultata uz uvažavanje kovarijanse grešaka i dozvoljene negativne koeficijente. 

Moja kvantna adaptacija:
- Učim više kvantnih prediktivnih stanja iz istorijskih prelaza.
- Merim kako njihove greške međusobno zavise.
- Lagranžovim multiplikatorima određujem koeficijente minimalne varijanse.
- Negativne koeficijente koristim za destruktivnu interferenciju amplituda u Qiskit kolu.
- Iz normalizovanih amplituda dobijam raspodelu kombinacija.

Posebna vrednost ove ideje je mogućnost potiskivanja zajedničkih grešaka prediktora. 


Quantum Markowitz-Lagrange V1 koristi četiri adaptivna prediktora. Njihove istorijske greške određuju kovarijansu, a Lagranžov postupak koeficijente minimalne varijanse. Qiskit zatim kombinuje amplitude preko interferencije. Negativni koeficijenti ulaze u kolo promenom faze.

Kombinacija se predstavlja kroz osam grupa brojeva, pomoću petokubitnih stanja i dva pomoćna kubita. Model može predložiti ranije neviđenu kombinaciju.

Ograničenje V1 je da neposredno uči zavisnosti unutar grupa. Grupe se povezuju uslovom izbora tačno sedam brojeva. Minimum varijanse grešaka amplituda ne garantuje minimum greške konačne predikcije.
"""
