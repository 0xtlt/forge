<?php
declare(strict_types=1);
namespace Forge;

if (PHP_VERSION_ID < 80100 || PHP_INT_SIZE !== 8 || !extension_loaded('FFI')) {
    throw new \RuntimeException('Forge requires 64-bit PHP 8.1+ with FFI');
}

function _integer(int $value, int $min, int $max): int {
    if ($value < $min || $value > $max) {
        throw new \ValueError("Hub integer outside [$min, $max]");
    }
    return $value;
}

function _boolean(bool $value): int {
    return (int)$value;
}

function _float(float $value, float $limit): float {
    if (!is_finite($value) || abs($value) > $limit) {
        throw new \ValueError('Hub floating-point value out of range');
    }
    return $value;
}

// FFI transports a uint64_t in the bits of a signed PHP integer. Divide
// decimal input by two before shifting so no intermediate becomes a float.
function _u64(int|string $value): int {
    if (is_int($value)) {
        return _integer($value, 0, PHP_INT_MAX);
    }
    if (!preg_match('/\A(?:0|[1-9][0-9]{0,19})\z/', $value) ||
        (strlen($value) === 20 && strcmp($value, '18446744073709551615') > 0)) {
        throw new \ValueError('Expected an unsigned 64-bit integer');
    }
    $last = (int)substr($value, -1);
    $half = (int)substr($value, 0, -1) * 5 + intdiv($last, 2);
    return ($half << 1) | ($last & 1);
}

function _unsigned(int $value): int|string {
    return $value < 0 ? sprintf('%u', $value) : $value;
}

function _bytes(\FFI $ffi, string $value, bool $utf8): ?\FFI\CData {
    if ($utf8 && preg_match('//u', $value) !== 1) {
        throw new \ValueError('Expected a UTF-8 StrView');
    }
    $len = strlen($value);
    if (!$len) return null;
    $buf = $ffi->new("uint8_t[$len]");
    \FFI::memcpy($buf, $value, $len);
    return $buf;
}
