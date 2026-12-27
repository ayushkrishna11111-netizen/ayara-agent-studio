FROM python:3.11-slim

WORKDIR /app

RUN printf "openssl_conf = openssl_init\n[openssl_init]\nssl_conf = ssl_sect\n[ssl_sect]\nsystem_default = system_default_sect\n[system_default_sect]\nGroups = X25519:secp256r1:secp384r1\n" > /tmp/openssl.cnf

COPY requirements.txt .
RUN OPENSSL_CONF=/tmp/openssl.cnf pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

ENV AYARA_HOST=0.0.0.0

CMD ["python", "studio_ui.py"]
