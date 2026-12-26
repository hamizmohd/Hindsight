package io.github.hamizmohd.hindsight;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/** Requests to one Hindsight server, which never leak the access key. */
final class Connection {
    private static final List<String> LOCAL = List.of("127.0.0.1", "localhost", "[::1]");

    private final String base;
    private final String key;
    private final long timeout; // milliseconds
    private final int retries;
    private final long backoff;
    private final HttpClient client;

    Connection(String baseUrl, String key, Duration timeout, int retries, Duration backoff, boolean allowHttp) {
        URI parts;
        try {
            parts = URI.create(baseUrl);
        } catch (IllegalArgumentException | NullPointerException e) {
            parts = URI.create("");
        }
        String scheme = parts.getScheme() == null ? "" : parts.getScheme().toLowerCase(java.util.Locale.ROOT);
        if (!List.of("http", "https").contains(scheme) || parts.getHost() == null || parts.getUserInfo() != null) {
            throw new ContractError("baseUrl must look like https://host[:port]");
        }
        if (key != null && !key.matches("[!-~]+")) {
            throw new ContractError("The access key has spaces, line breaks or non-ASCII characters");
        }
        if (key != null && scheme.equals("http") && !LOCAL.contains(parts.getHost()) && !allowHttp) {
            throw new ContractError("Refusing to send the access key over plain http; use https or allowHttp()");
        }
        this.timeout = (long) (Check.seconds(timeout, "timeout") * 1000);
        this.backoff = (long) (Check.seconds(backoff, "backoff") * 1000);
        if (this.timeout <= 0 || retries < 0) {
            throw new ContractError("retries must be >= 0, and timeout at least a millisecond");
        }
        this.base = baseUrl.replaceAll("/+$", "");
        this.key = key;
        this.retries = retries;
        this.client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .followRedirects(HttpClient.Redirect.NEVER) // could carry the access key to another host
                .connectTimeout(Duration.ofMillis(this.timeout))
                .build();
    }

    String rolloutUrl(String rolloutId) {
        String name = URLEncoder.encode(Check.text(rolloutId, "rolloutId"), StandardCharsets.UTF_8);
        return base + "/api/rollouts/" + name.replace("+", "%20");
    }

    private String scrub(String message) {
        if (key == null) {
            return message;
        }
        String end = key.substring(key.lastIndexOf('_') + 1);
        String clean = key.length() >= 4 ? message.replace(key, "***") : message;
        return end.length() >= 4 ? clean.replace(end, "***") : clean;
    }

    /** GET, or POST when there is a body. A body is sent again byte for byte. */
    Map<String, Object> request(String url, String body) {
        HttpRequest.Builder made = HttpRequest.newBuilder(URI.create(url)).header("Content-Type", "application/json");
        if (key != null) {
            made.header("Authorization", "Bearer " + key);
        }
        HttpRequest request = (body == null ? made.GET() : made.POST(HttpRequest.BodyPublishers.ofString(body))).build();
        String problem = "";
        int status = 0;
        try {
            for (int attempt = 0; attempt <= retries; attempt++) {
                if (attempt > 0) {
                    Thread.sleep(backoff << Math.min(attempt - 1, 20));
                }
                try {
                    HttpResponse<String> answer = send(request);
                    status = answer.statusCode();
                    if (status >= 200 && status < 300) {
                        return Json.readObject(answer.body());
                    }
                    problem = "the server answered " + status + ": " + detail(answer.body());
                    if (status < 500 && !List.of(408, 425, 429).contains(status)) {
                        break; // asking again would get the same answer
                    }
                } catch (IOException | IllegalArgumentException e) {
                    status = 0;
                    problem = e.getClass().getSimpleName() + ": " + e.getMessage();
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            status = 0;
            problem = "the thread was interrupted";
        }
        throw new ReportError(scrub("Rollout request failed, " + problem), status);
    }

    /** The client's own limit ends with the first byte of the answer. This one covers all of it. */
    private HttpResponse<String> send(HttpRequest request) throws IOException, InterruptedException {
        CompletableFuture<HttpResponse<String>> coming =
                client.sendAsync(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        try {
            return coming.get(timeout, TimeUnit.MILLISECONDS);
        } catch (TimeoutException e) {
            throw new IOException("no complete answer in " + timeout + " ms");
        } catch (ExecutionException e) {
            throw e.getCause() instanceof IOException cause ? cause : new IOException(e.getCause());
        } finally {
            coming.cancel(true);
        }
    }

    private static String detail(String body) {
        try {
            String said = String.valueOf(Json.readObject(body).get("detail"));
            return said.substring(0, Math.min(300, said.length()));
        } catch (IllegalArgumentException e) {
            return "no reason given";
        }
    }
}
