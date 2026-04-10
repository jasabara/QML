import numpy as np


# 1
def Q_state(a, b):
    psi = np.array([a], [b], dtype=complex)
    prob_total = np.abs(a)**2 + np.abs(b)**2
    is_valid = np.isclose(prob_total, 1.0)

    return psi, prob_total, is_valid


# 2
def bloch_coordinates(psi):

    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.array([[1, 0], [0, -1]])

    bra = psi.conj().T

    x = (bra @ X @ psi).real[0, 0]
    y = (bra @ Y @ psi).real[0, 0]
    z = (bra @ Z @ psi).real[0, 0]

    return x, y, z


# 3
def check_observable(A):

    A_dagger = A.conj().T

    is_hermitian = np.allclose(A, A_dagger)

    if not is_hermitian:
        return False, None, None

    eigenvalues, eigenvectors = np.linalg.eigh(A)

    return is_hermitian, eigenvalues, eigenvectors


def calculate_expectation(psi, A):

    bra = psi.conj().T

    expectation_matrix = bra @ A @ psi

    expectation_value = expectation_matrix.real[0, 0]

    return expectation_value


def simulate_measurement(psi, shots=1000):

    prob0 = np.abs(psi[0, 0])**2

    prob1 = np.abs(psi[1, 0])**2

    probabilities = [prob0, prob1]

    outcomes = np.random.choice([0, 1], size=shots, p=probabilities)

    results_as_z = np.where(outcomes == 0, 1, -1)
    empirical_average = np.mean(results_as_z)

    return outcomes, empirical_average

#  1: เตรียมสถานะ (เตรียมลูกบอล)
#  2: ดูตำแหน่งบน Bloch Sphere (ดูว่าลูกบอลชี้ไปทางไหน)
#  3: เตรียมเครื่องวัด $A$ (เตรียมไม้บรรทัด)
#  4: คำนวณคำตอบทางทฤษฎี (ได้ค่าเฉลี่ยที่แม่นยำที่สุด)
#  5: ลองวัดจริงๆ หลายๆ ครั้ง (ดูว่าโลกแห่งความจริงที่เป็นการสุ่มเป็นอย่างไร)
