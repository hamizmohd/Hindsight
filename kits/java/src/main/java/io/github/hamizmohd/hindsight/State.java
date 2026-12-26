package io.github.hamizmohd.hindsight;

import java.util.Locale;

/** Where a rollout stands. */
public enum State {
    RUNNING,
    COMPLETED,
    ROLLED_BACK,
    ABORTED,
    /** The router has no recent answer from the server. */
    UNKNOWN;

    final String word = name().toLowerCase(Locale.ROOT);

    /** Null for a word that no server should say. */
    static State of(Object word) {
        for (State state : values()) {
            if (state != UNKNOWN && state.word.equals(word)) {
                return state;
            }
        }
        return null;
    }
}
