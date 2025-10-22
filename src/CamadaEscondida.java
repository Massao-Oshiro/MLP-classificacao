public class CamadaEscondida extends Camada {
    public CamadaEscondida(int numNeuronios, int numEntradas, Ativacao ativacao, double learningRate) {
        super(numNeuronios, numEntradas, learningRate);
        for(int i = 0; i < numNeuronios; i++) {
            neuronios.add(new NeuronioEscondido(numEntradas, ativacao, this.learningRate));
        }
    }
}
