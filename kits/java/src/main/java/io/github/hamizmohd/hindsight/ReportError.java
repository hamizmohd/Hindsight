package io.github.hamizmohd.hindsight;

/** The server could not be reached or refused. Nothing secret is in the message. */
public final class ReportError extends ContractError {
    private static final long serialVersionUID = 1L;

    private final int status;

    ReportError(String message, int status) {
        super(message);
        this.status = status;
    }

    /** The HTTP status of the server's answer, or 0 if there was none. */
    public int status() {
        return status;
    }
}
