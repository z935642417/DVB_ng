# BCH Implementation Plan - Sub-task A: GF(2^m) Galois Field

> **For agentic workers:** Use superpowers:test-driven-development for each step.

**Goal:** Implement Galois Field GF(2^m) arithmetic with log/anti-log tables, verified with GF(16) (m=4).

**Architecture:** Pure NumPy implementation for performance. Log/anti-log tables for O(1) multiplication. Primitive polynomials from DVB-S2 standard.

**Tech Stack:** Python 3.8+, NumPy, pytest

---

## Task 1: GaloisField Class Structure

**Files:**
- Create: `dvb_ng/fec/gf.py`
- Test: `tests/unit/test_gf.py`

**Primitive Polynomials (from DVB-S2 standard):**
- m=4: x^4 + x + 1 (0b10011)
- m=14: x^14 + x^5 + x^3 + x + 1 (0b100000000101001)
- m=16: x^16 + x^5 + x^3 + x^2 + 1 (0b10000000011010011)

---

### Step 1: Write failing test for GF creation

```python
def test_gf_creation():
    """Test GF(2^4) creation."""
    from dvb_ng.fec.gf import GaloisField
    gf = GaloisField(m=4)
    assert gf.m == 4
    assert gf.q == 16
    assert gf.primitive_poly == 0b10011
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_creation -v`
**Expected:** FAIL - ImportError

---

### Step 2: Implement minimal GF class

```python
class GaloisField:
    """Galois Field GF(2^m) arithmetic."""
    
    PRIMITIVE_POLYS = {
        4: 0b10011,   # x^4 + x + 1
        14: 0b100000000101001,  # x^14 + x^5 + x^3 + x + 1
        16: 0b10000000011010011, # x^16 + x^5 + x^3 + x^2 + 1
    }
    
    def __init__(self, m: int):
        self.m = m
        self.q = 2 ** m
        self.primitive_poly = self.PRIMITIVE_POLYS[m]
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_creation -v`
**Expected:** PASS

---

### Step 3: Write test for log table generation

```python
def test_gf_log_tables():
    """Test log/anti-log tables are correctly built."""
    gf = GaloisField(m=4)
    
    # alpha^0 = 1
    assert gf.log_table[1] == 0
    assert gf.alog_table[0] == 1
    
    # alpha^1 = 2 (binary 0010)
    assert gf.alog_table[1] == 2
    
    # alpha^2 = 4 (binary 0100)
    assert gf.alog_table[2] == 4
    
    # alpha^4 = alpha + 1 = 3 (due to x^4 = x + 1)
    # This is a key property of the primitive polynomial
    assert gf.alog_table[4] == 3  # 0b0011
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_log_tables -v`
**Expected:** FAIL - AttributeError

---

### Step 4: Implement log table generation

```python
def __init__(self, m: int):
    self.m = m
    self.q = 2 ** m
    self.primitive_poly = self.PRIMITIVE_POLYS[m]
    self._build_tables()

def _build_tables(self):
    """Build log and anti-log tables."""
    self.log_table = np.zeros(self.q, dtype=np.int32)
    self.alog_table = np.zeros(self.q, dtype=np.int32)
    
    alpha_i = 1  # alpha^0
    for i in range(self.q - 1):
        self.alog_table[i] = alpha_i
        self.log_table[alpha_i] = i
        
        # Multiply by alpha (x)
        alpha_i = alpha_i << 1
        if alpha_i >= self.q:
            alpha_i ^= self.primitive_poly
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_log_tables -v`
**Expected:** PASS

---

### Step 5: Write test for addition

```python
def test_gf_addition():
    """Test GF addition is XOR."""
    gf = GaloisField(m=4)
    
    assert gf.add(5, 3) == 5 ^ 3  # 6
    assert gf.add(0, 7) == 7
    assert gf.add(15, 15) == 0  # Self-inverse
    assert gf.add(5, 0) == 5
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_addition -v`
**Expected:** FAIL - AttributeError

---

### Step 6: Implement addition

```python
def add(self, a: int, b: int) -> int:
    """Add two field elements (XOR in GF(2^m))."""
    return a ^ b
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_addition -v`
**Expected:** PASS

---

### Step 7: Write test for multiplication

```python
def test_gf_multiplication():
    """Test GF multiplication using log tables."""
    gf = GaloisField(m=4)
    
    # 1 * a = a
    assert gf.multiply(1, 5) == 5
    assert gf.multiply(5, 1) == 5
    
    # 0 * a = 0
    assert gf.multiply(0, 7) == 0
    assert gf.multiply(7, 0) == 0
    
    # Commutative: a * b = b * a
    assert gf.multiply(3, 5) == gf.multiply(5, 3)
    
    # alpha * alpha = alpha^2
    # alpha=2, alpha^2=4
    assert gf.multiply(2, 2) == 4
    
    # alpha^2 * alpha^3 = alpha^5
    # 4 * 8 = alog[(log[4]+log[8])%15] = alog[(2+3)%15] = alog[5]
    result = gf.multiply(4, 8)
    expected = gf.alog_table[5]
    assert result == expected
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_multiplication -v`
**Expected:** FAIL - AttributeError

---

### Step 8: Implement multiplication

```python
def multiply(self, a: int, b: int) -> int:
    """Multiply two field elements using log tables."""
    if a == 0 or b == 0:
        return 0
    log_sum = (self.log_table[a] + self.log_table[b]) % (self.q - 1)
    return self.alog_table[log_sum]
```

**Run:** `pytest/unit/test_gf.py::test_gf_multiplication -v`
**Expected:** PASS

---

### Step 9: Write test for inverse

```python
def test_gf_inverse():
    """Test multiplicative inverse."""
    gf = GaloisField(m=4)
    
    # a * a^-1 = 1
    for a in range(1, gf.q):
        inv = gf.inverse(a)
        product = gf.multiply(a, inv)
        assert product == 1, f"Failed for a={a}, inv={inv}"
    
    # Inverse of 1 is 1
    assert gf.inverse(1) == 1
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_inverse -v`
**Expected:** FAIL - AttributeError

---

### Step 10: Implement inverse

```python
def inverse(self, a: int) -> int:
    """Compute multiplicative inverse."""
    if a == 0:
        raise ZeroDivisionError("Inverse of zero")
    log_inv = (-self.log_table[a]) % (self.q - 1)
    return self.alog_table[log_inv]
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_inverse -v`
**Expected:** PASS

---

### Step 11: Write test for division

```python
def test_gf_division():
    """Test GF division."""
    gf = GaloisField(m=4)
    
    # a / a = 1
    for a in range(1, gf.q):
        result = gf.divide(a, a)
        assert result == 1
    
    # a / 1 = a
    for a in range(gf.q):
        assert gf.divide(a, 1) == a
    
    # 0 / a = 0
    for a in range(1, gf.q):
        assert gf.divide(0, a) == 0
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_division -v`
**Expected:** FAIL - AttributeError

---

### Step 12: Implement division

```python
def divide(self, a: int, b: int) -> int:
    """Divide two field elements."""
    if b == 0:
        raise ZeroDivisionError("Division by zero")
    if a == 0:
        return 0
    log_diff = (self.log_table[a] - self.log_table[b]) % (self.q - 1)
    return self.alog_table[log_diff]
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_division -v`
**Expected:** PASS

---

### Step 13: Write test for power

```python
def test_gf_power():
    """Test GF exponentiation."""
    gf = GaloisField(m=4)
    
    # a^0 = 1
    for a in range(1, gf.q):
        assert gf.power(a, 0) == 1
    
    # a^1 = a
    for a in range(gf.q):
        assert gf.power(a, 1) == a
    
    # alpha^2 = 4
    assert gf.power(2, 2) == 4
    
    # (alpha^2)^3 = alpha^6
    result = gf.power(4, 3)
    expected = gf.alog_table[6]
    assert result == expected
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_power -v`
**Expected:** FAIL - AttributeError

---

### Step 14: Implement power

```python
def power(self, a: int, n: int) -> int:
    """Compute a^n."""
    if a == 0:
        return 0 if n > 0 else 1
    if n == 0:
        return 1
    log_pow = (n * self.log_table[a]) % (self.q - 1)
    return self.alog_table[log_pow]
```

**Run:** `pytest tests/unit/test_gf.py::test_gf_power -v`
**Expected:** PASS

---

### Step 15: Write comprehensive GF(16) verification test

```python
def test_gf16_complete_verification():
    """Complete verification against known GF(16) tables."""
    gf = GaloisField(m=4)
    
    # Verify log table against known values
    # alpha = 2, alpha^4 = alpha + 1 = 3 (mod primitive poly)
    known_alog = [1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9]
    for i, expected in enumerate(known_alog):
        assert gf.alog_table[i] == expected, f"alog[{i}] should be {expected}, got {gf.alog_table[i]}"
    
    # Verify field properties
    # Closure: a * b in field
    for a in range(gf.q):
        for b in range(gf.q):
            product = gf.multiply(a, b)
            assert 0 <= product < gf.q
    
    # Associative: (a * b) * c = a * (b * c)
    for a in range(1, gf.q):
        for b in range(1, gf.q):
            for c in range(1, gf.q):
                left = gf.multiply(gf.multiply(a, b), c)
                right = gf.multiply(a, gf.multiply(b, c))
                assert left == right
```

**Run:** `pytest tests/unit/test_gf.py::test_gf16_complete_verification -v`
**Expected:** PASS

---

### Step 16: Commit Sub-task A

```bash
git add dvb_ng/fec/gf.py tests/unit/test_gf.py
git commit -m "feat(fec): add Galois Field GF(2^m) arithmetic with log tables

- Implement GF(2^m) with primitive polynomials for m=4,14,16
- Log/anti-log tables for O(1) multiplication
- Add, multiply, divide, inverse, power operations
- Full test coverage with GF(16) verification

Sub-task A of BCH implementation (Issue #2)"
```

---

## Summary

**Sub-task A Complete:**
- ✅ GaloisField class with log/anti-log tables
- ✅ All arithmetic operations (add, mul, div, inv, pow)
- ✅ Primitive polynomials for m=4, 14, 16
- ✅ Comprehensive tests with GF(16) verification
- ✅ Performance: O(1) multiplication

**Next:** Sub-task B - BCH encoder/decoder with m=4,n=15
