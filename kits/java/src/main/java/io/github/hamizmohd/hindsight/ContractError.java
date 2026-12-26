package io.github.hamizmohd.hindsight;

/** Wrong input. The message says what to change. */
public class ContractError extends RuntimeException {
    private static final long serialVersionUID = 1L;

    ContractError(String message) {
        super(message);
    }
}
