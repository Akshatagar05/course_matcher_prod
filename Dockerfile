FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir .
# Equivalent alternative, if you'd rather build from requirements.txt:
#   COPY requirements.txt .
#   RUN pip install --no-cache-dir -r requirements.txt
#   RUN pip install --no-cache-dir --no-deps .

COPY main.py .
COPY data/ data/

# Production DB should be Postgres, passed via COURSE_MATCHER_DATABASE_URL --
# the sqlite default below is only useful for a smoke-test container.
ENV COURSE_MATCHER_DATABASE_URL=sqlite:////app/var/course_matcher.db
RUN mkdir -p /app/var

# SEC-1 fix: this image ran as root by default (no USER instruction
# anywhere), which is a larger container-escape/privilege-escalation
# surface than necessary and fails common container security scanning
# baselines. /app/var is created and chown'd before switching users
# since the app needs to write course_matcher.db there at runtime.
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["course-matcher"]
CMD ["--help"]
