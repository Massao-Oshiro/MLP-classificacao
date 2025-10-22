public abstract class Neuronio {
    protected final int numEntradas;
    protected final double[] pesos;
    protected double bias;
    protected final double learningRate;
    protected double saida;
    protected double somatorio;

    public Neuronio(int numEntradas, double learningRate) {
        this.numEntradas =  numEntradas;
        this.learningRate = learningRate;
        pesos = new double[numEntradas];
        bias = 0;
        saida = 0;
        somatorio = 0;
        iniciarPesos();
    }

    private void iniciarPesos() {
        for(int i = 0; i < numEntradas; i++) {
            pesos[i] = Math.random();
        }
    }

    public double getLearningRate() { return learningRate; }

    public double getSaida() { return saida; }

    public double getSomatorio() { return somatorio; }

    public double[] getPesos() { return pesos; }

    public abstract double feedForward(double[] entradas);

    public abstract void backPropagation(double[] entradas, double gradiente);
}
