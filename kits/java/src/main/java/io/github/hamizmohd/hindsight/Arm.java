package io.github.hamizmohd.hindsight;

/** The model a unit meets. */
public enum Arm {
    /** The new model. */
    CANDIDATE("candidate"),
    /** The current model. */
    CONTROL("control");

    final String word;

    Arm(String word) {
        this.word = word;
    }
}
