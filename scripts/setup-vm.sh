#!/usr/bin/env bash
# One-time setup for the Oracle Cloud VM.
# Run this after SSH-ing into the VM as the 'ubuntu' user.
set -euo pipefail

# Install Docker Engine
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker ubuntu

# Clone the repo
git clone https://github.com/b-rine/veille.git ~/veille

# Set up environment file (default dev credentials are fine for a demo)
cp ~/veille/.env.example ~/veille/.env

# Open ports in the OS-level iptables firewall.
# Oracle Ubuntu blocks ports via iptables even when the OCI Security List allows
# them — both layers must be opened or connections will be silently dropped.
sudo iptables -I INPUT -p tcp --dport 8000 -j ACCEPT
sudo iptables -I INPUT -p tcp --dport 3000 -j ACCEPT
sudo apt-get install -y iptables-persistent
sudo netfilter-persistent save

echo ""
echo "VM setup complete. Remaining manual steps:"
echo ""
echo "1. OCI Console → Networking → VCN → Security Lists → Default Security List"
echo "   Add ingress rules: TCP port 8000 and TCP port 3000, source 0.0.0.0/0"
echo ""
echo "2. Generate a deploy SSH keypair on your LOCAL machine:"
echo "   ssh-keygen -t ed25519 -f ~/.ssh/veille_deploy -N \"\""
echo "   Then append the public key to ~/.ssh/authorized_keys on this VM:"
echo "   echo '<contents of ~/.ssh/veille_deploy.pub>' >> ~/.ssh/authorized_keys"
echo ""
echo "3. Add these secrets to GitHub → Settings → Secrets → Actions:"
echo "   ORACLE_HOST       = $(curl -s ifconfig.me)"
echo "   ORACLE_SSH_USER   = ubuntu"
echo "   ORACLE_SSH_KEY    = <contents of ~/.ssh/veille_deploy (private key)>"
echo ""
echo "4. Push a commit to main to trigger the first deploy."
echo "   After the push-image job runs, set the GHCR package to public:"
echo "   github.com/b-rine → Packages → veille → Package settings → Change visibility → Public"
