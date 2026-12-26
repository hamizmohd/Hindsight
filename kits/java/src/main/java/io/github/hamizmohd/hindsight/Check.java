package io.github.hamizmohd.hindsight;

import java.time.Duration;

/** Checks of what callers give. */
final class Check {
    private Check() {}

    static String text(String value, String what) {
        if (value == null || value.isEmpty()) {
            throw new ContractError(what + " must be a non-empty string");
        }
        return unicode(value, what);
    }

    static String unicode(String value, String what) {
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (Character.isHighSurrogate(c)
                    && i + 1 < value.length()
                    && Character.isLowSurrogate(value.charAt(i + 1))) {
                i++;
            } else if (Character.isSurrogate(c)) {
                throw new ContractError(what + " is not valid Unicode");
            }
        }
        return value;
    }

    static double finite(double value, String what) {
        if (!Double.isFinite(value)) {
            throw new ContractError(what + " must be finite, not " + value);
        }
        return value;
    }

    /** A number, or true and false as 1 and 0. Whole numbers stay exact. */
    static Number number(Object value, String what) {
        if (value instanceof Boolean yes) {
            return yes ? 1L : 0L;
        }
        if (value instanceof Long || value instanceof Integer || value instanceof Short || value instanceof Byte) {
            return ((Number) value).longValue();
        }
        if (value instanceof Number n) {
            return finite(n.doubleValue(), what);
        }
        throw new ContractError(
                what + " must be a number, not " + (value == null ? "null" : value.getClass().getSimpleName()));
    }

    /** In seconds. */
    static double seconds(Duration value, String what) {
        if (value == null || value.isNegative()) {
            throw new ContractError(what + " must be a duration of 0 or more");
        }
        return value.getSeconds() + value.getNano() / 1e9;
    }
}
