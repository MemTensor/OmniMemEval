FROM akhatua/cooperbench-pallets-click:task2800
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ripgrep && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y --no-install-recommends nodejs && rm -rf /var/lib/apt/lists/*
RUN npm install -g @openai/codex@0.154.0
RUN git config --system --add safe.directory '*' && git config --system user.email dev@example.com && git config --system user.name dev
RUN pip uninstall -y click Jinja2 2>/dev/null; pip install --no-cache-dir markupsafe==3.0.4 pytest==9.1.1 pytest-mock==3.15.1 pytest-xdist==3.8.0
COPY team.pth /opt/teamstatebench/team.pth
RUN cp /opt/teamstatebench/team.pth "$(python -c 'import site;print(site.getsitepackages()[0])')/team.pth"
ENV PYTHONDONTWRITEBYTECODE=1 COLUMNS=200
WORKDIR /workspace/team
ENTRYPOINT []
