public enum Ativacao {
    RELU {
        @Override
        public double ativacao(double x) {
            return x > 0 ? x : 0;
        }

        @Override
        public double derivada(double x) {
            return x > 0 ? 1 : 0;
        }
    },
    SIGMOID {
        @Override
        public double ativacao(double x) {
            return 1 / (1 + Math.exp(-x));
        }

        @Override
        public double derivada(double x) {
            double sig = ativacao(x);
            return sig * (1 - sig);
        }
    };

    public abstract double ativacao(double x);
    public abstract double derivada(double x);
}
