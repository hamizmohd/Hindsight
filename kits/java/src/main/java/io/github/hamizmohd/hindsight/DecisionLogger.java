package io.github.hamizmohd.hindsight;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileAttribute;
import java.nio.file.attribute.PosixFilePermissions;
import java.time.Instant;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Append-only JSON-lines files in a folder, the same as those of the Python kit, whose {@code
 * DecisionLogger.export} joins them. Every logger writes its own files, so programs never mix. Many
 * threads can share one logger.
 */
public final class DecisionLogger implements AutoCloseable {
    private final Path directory;
    private final boolean fsync;
    private final Map<String, FileOutputStream> open = new HashMap<>();
    private long started;

    public DecisionLogger(Path directory) {
        this(directory, false);
    }

    /** With {@code fsync}, each record is on the disk before the call returns. This is slow. */
    public DecisionLogger(Path directory, boolean fsync) {
        this.directory = directory;
        this.fsync = fsync;
        try {
            Files.createDirectories(directory);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static String fresh() {
        return UUID.randomUUID().toString().replace("-", "");
    }

    /** A new file. Only its owner can read it, where the system knows such rights. */
    private FileOutputStream begin(String kind) throws IOException {
        // Names sort in the order of writing, even if the clock stands still or goes back.
        started = Math.max(System.currentTimeMillis() * 1_000_000, started + 1);
        File file = directory
                .resolve(String.format(
                        "%s-%020d-%d-%s.jsonl",
                        kind, started, ProcessHandle.current().pid(), fresh().substring(0, 8)))
                .toFile();
        boolean posix = directory.getFileSystem().supportedFileAttributeViews().contains("posix");
        FileAttribute<?>[] rights = posix
                ? new FileAttribute<?>[] {
                    PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-------"))
                }
                : new FileAttribute<?>[0];
        Files.createFile(file.toPath(), rights);
        // Not a channel: those close for good when a thread is interrupted.
        return new FileOutputStream(file, true);
    }

    private synchronized void append(String kind, Map<String, Object> record) {
        byte[] line = (Json.write(record) + "\n").getBytes(StandardCharsets.US_ASCII);
        try {
            FileOutputStream file = open.get(kind);
            if (file == null) {
                file = begin(kind);
                open.put(kind, file);
            }
            file.write(line);
            if (fsync) {
                file.getFD().sync();
            }
        } catch (IOException e) {
            drop(kind); // it may end in half a line, so the next record starts a new file
            throw new UncheckedIOException(e);
        }
    }

    private void drop(String kind) {
        FileOutputStream file = open.remove(kind);
        if (file != null) {
            try {
                file.close();
            } catch (IOException e) {
                // Every record was written before its call returned.
            }
        }
    }

    private static double at(Instant when) {
        Instant at = when == null ? Instant.now() : when;
        return at.getEpochSecond() + at.getNano() / 1e9;
    }

    /** Returns the decision's id, which {@link #logOutcome} needs. */
    public String logDecision(String action, double propensity, Map<String, ?> features, String unit) {
        return logDecision(action, propensity, features, unit, null, null);
    }

    /**
     * Returns the decision's id, which {@link #logOutcome} needs.
     *
     * @param propensity the probability that this action was drawn with
     * @param features numbers, booleans and strings: only what was known before the decision
     * @param unit who it was about, or null
     * @param decisionId an id of your own, or null
     * @param at when, or null for now
     */
    public String logDecision(
            String action, double propensity, Map<String, ?> features, String unit, String decisionId, Instant at) {
        if (!(propensity > 0 && propensity <= 1)) {
            throw new ContractError("propensity must be in (0, 1]: log the probability actually used");
        }
        Map<String, Object> x = new LinkedHashMap<>();
        features.forEach((name, value) -> {
            String what = "Feature '" + Check.text(name, "A feature name") + "'";
            x.put(name, value instanceof String s ? Check.unicode(s, what) : Check.number(value, what));
        });
        Map<String, Object> record = new LinkedHashMap<>();
        String id = decisionId == null ? fresh() : Check.text(decisionId, "decisionId");
        record.put("id", id);
        record.put("at", at(at));
        record.put("action", Check.text(action, "action"));
        record.put("p", propensity);
        record.put("x", x);
        if (unit != null) {
            record.put("unit", Check.text(unit, "unit"));
        }
        append("decisions", record);
        return id;
    }

    /** What happened. Metrics may arrive one at a time and in any program. */
    public void logOutcome(String decisionId, Map<String, ?> outcomes) {
        logOutcome(decisionId, outcomes, null);
    }

    public void logOutcome(String decisionId, Map<String, ?> outcomes, Instant at) {
        Map<String, Object> y = new LinkedHashMap<>();
        outcomes.forEach((name, value) ->
                y.put(Check.text(name, "A metric name"), Check.number(value, "Outcome '" + name + "'")));
        if (y.isEmpty()) {
            throw new ContractError("outcomes is empty");
        }
        Map<String, Object> record = new LinkedHashMap<>();
        record.put("id", Check.text(decisionId, "decisionId"));
        record.put("at", at(at));
        record.put("y", y);
        append("outcomes", record);
    }

    @Override
    public synchronized void close() {
        drop("decisions");
        drop("outcomes");
    }
}
