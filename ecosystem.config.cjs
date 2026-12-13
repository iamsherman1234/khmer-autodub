module.exports = {
  apps: [{
    name: 'khmer-autodub',
    cwd: __dirname,
    script: 'python3',
    args: 'src/dashboard_server.py --host 127.0.0.1 --port 7225',
    interpreter: 'none',
    instances: 1,
    exec_mode: 'fork',
    autorestart: true,
    restart_delay: 3000,
    env: {
      HOST: '127.0.0.1',
      PORT: '7225',
      PYTHONUNBUFFERED: '1'
    }
  }]
};
