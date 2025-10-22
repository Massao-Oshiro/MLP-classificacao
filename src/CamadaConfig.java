public class CamadaConfig {
    private Integer numNeuronios;
    private Ativacao ativacao;

    public CamadaConfig(Integer numNeuronios, Ativacao ativacao) {
        this.numNeuronios = numNeuronios;
        this.ativacao = ativacao;
    }

    public Integer getNumNeuronios() { return numNeuronios; }

    public Ativacao getAtivacao() { return ativacao; }
}
