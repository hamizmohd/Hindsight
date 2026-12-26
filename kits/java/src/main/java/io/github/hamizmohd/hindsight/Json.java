package io.github.hamizmohd.hindsight;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** As much JSON as this kit needs, so that it depends on nothing. */
final class Json {
    private static final int DEEPEST = 100;

    private final String text;
    private int at;

    private Json(String text) {
        this.text = text;
    }

    /**
     * Pure ASCII, character by character what Python's json.dumps writes for strings: the
     * assignment of a unit is a hash of this text.
     */
    static String write(Object value) {
        StringBuilder out = new StringBuilder();
        write(value, out);
        return out.toString();
    }

    private static void write(Object value, StringBuilder out) {
        if (value instanceof String s) {
            quote(s, out);
        } else if (value instanceof Double d) {
            // Whole numbers without ".0", as in the other kits.
            boolean whole = d == Math.rint(d) && Math.abs(d) < 1L << 53;
            out.append(whole ? Long.toString(d.longValue()) : d.toString());
        } else if (value instanceof Map<?, ?> map) {
            String between = "{";
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                out.append(between);
                quote((String) entry.getKey(), out);
                out.append(": ");
                write(entry.getValue(), out);
                between = ", ";
            }
            out.append(map.isEmpty() ? "{}" : "}");
        } else if (value instanceof List<?> list) {
            out.append('[');
            for (int i = 0; i < list.size(); i++) {
                out.append(i == 0 ? "" : ", ");
                write(list.get(i), out);
            }
            out.append(']');
        } else {
            out.append(value); // null, true, false and whole numbers
        }
    }

    private static void quote(String s, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                default -> {
                    if (c >= ' ' && c <= '~') {
                        out.append(c);
                    } else {
                        out.append("\\u");
                        for (int shift = 12; shift >= 0; shift -= 4) {
                            out.append(Character.forDigit(c >> shift & 15, 16));
                        }
                    }
                }
            }
        }
        out.append('"');
    }

    /** Maps, lists, strings, Long, Double, Boolean and null. */
    static Object read(String text) {
        Json json = new Json(text);
        try {
            Object value = json.value(0);
            json.space();
            if (json.at < text.length()) {
                throw json.wrong();
            }
            return value;
        } catch (IndexOutOfBoundsException | NumberFormatException e) {
            throw json.wrong();
        }
    }

    @SuppressWarnings("unchecked") // the keys of an object are always strings
    static Map<String, Object> readObject(String text) {
        if (read(text) instanceof Map<?, ?> map) {
            return (Map<String, Object>) map;
        }
        throw new IllegalArgumentException("not a JSON object");
    }

    private IllegalArgumentException wrong() {
        return new IllegalArgumentException("not JSON at character " + at);
    }

    private void space() {
        while (at < text.length() && " \t\r\n".indexOf(text.charAt(at)) >= 0) {
            at++;
        }
    }

    private boolean next(char c) {
        space();
        if (text.charAt(at) != c) {
            return false;
        }
        at++;
        return true;
    }

    private void expect(char c) {
        if (!next(c)) {
            throw wrong();
        }
    }

    private Object value(int depth) {
        if (depth > DEEPEST) {
            throw wrong();
        }
        if (next('{')) {
            Map<String, Object> map = new LinkedHashMap<>();
            if (next('}')) {
                return map;
            }
            do {
                expect('"');
                String key = string();
                expect(':');
                map.put(key, value(depth + 1));
            } while (next(','));
            expect('}');
            return map;
        }
        if (next('[')) {
            List<Object> list = new ArrayList<>();
            if (next(']')) {
                return list;
            }
            do {
                list.add(value(depth + 1));
            } while (next(','));
            expect(']');
            return list;
        }
        if (next('"')) {
            return string();
        }
        int from = at;
        while (at < text.length() && "+-.".indexOf(text.charAt(at)) + 1 + letter(text.charAt(at)) > 0) {
            at++;
        }
        String word = text.substring(from, at);
        switch (word) {
            case "null":
                return null;
            case "true":
                return true;
            case "false":
                return false;
            default:
                if (!word.matches("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?")) {
                    throw wrong();
                }
                if (word.matches("-?[0-9]{1,18}")) {
                    return Long.valueOf(word);
                }
                return Double.valueOf(word);
        }
    }

    private static int letter(char c) {
        return c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c == 'E' ? 1 : 0;
    }

    private String string() {
        StringBuilder out = new StringBuilder();
        while (true) {
            char c = text.charAt(at++);
            if (c == '"') {
                return out.toString();
            }
            if (c < ' ') {
                throw wrong();
            }
            if (c != '\\') {
                out.append(c);
                continue;
            }
            char escaped = text.charAt(at++);
            int known = "\"\\/bfnrt".indexOf(escaped);
            if (known >= 0) {
                out.append("\"\\/\b\f\n\r\t".charAt(known));
            } else if (escaped == 'u' && text.substring(at, at + 4).matches("[0-9a-fA-F]{4}")) {
                out.append((char) Integer.parseInt(text.substring(at, at + 4), 16));
                at += 4;
            } else {
                throw wrong();
            }
        }
    }
}
